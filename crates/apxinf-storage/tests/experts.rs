#![cfg(feature = "expert-cache")]

use apxinf_storage::{
    experts::{read_checked, ExpertSlice, ExpertSlots, Phase},
    FileStorageBackend, StorageError,
};
use std::io::Write;
use tempfile::NamedTempFile;

#[test]
fn verification_batches_count_only_distinct_misses() {
    for width in [30, 36] {
        for misses in [0, 1, 23, 24, 25, width] {
            let mut cache = ExpertSlots::new(384, 40, 24).unwrap();
            let ids: Vec<_> = (0..width).collect();
            let hits = cache
                .ensure(&ids[misses..], Phase::Decode, |_| Ok(()))
                .unwrap();
            let mut chunks = Vec::new();
            let slots = cache
                .ensure(&ids, Phase::Decode, |batch| {
                    chunks.push(batch.len());
                    Ok(())
                })
                .unwrap();
            assert_eq!(slots[misses..], hits);
            let expected = match misses {
                0 => vec![],
                1..=24 => vec![misses],
                _ => vec![24, misses - 24],
            };
            assert_eq!(chunks, expected);
            assert_eq!(
                cache
                    .ensure(&ids, Phase::Decode, |_| panic!("unexpected read"))
                    .unwrap(),
                slots
            );
        }
    }
}

#[test]
fn late_hits_survive_and_duplicates_keep_route_order() {
    let mut cache = ExpertSlots::new(6, 3, 2).unwrap();
    let first = cache.ensure(&[0, 1, 2], Phase::Decode, |_| Ok(())).unwrap();
    let slots = cache
        .ensure(&[4, 4, 0, 3, 0], Phase::Decode, |batch| {
            assert_eq!(batch.len(), 2);
            assert_eq!((batch[0].expert, batch[1].expert), (4, 3));
            Ok(())
        })
        .unwrap();
    // All initial scores tie. The two oldest unprotected slots are reused in order.
    assert_eq!(slots, [first[1], first[1], first[0], first[2], first[0]]);
}

#[test]
fn only_wide_prefill_is_discounted() {
    for phase in [Phase::Prefill, Phase::Decode] {
        let mut cache = ExpertSlots::new(4, 3, 1).unwrap();
        let older = cache.ensure(&[0], Phase::Decode, |_| Ok(())).unwrap()[0];
        let wide = cache.ensure(&[1, 2], phase, |_| Ok(())).unwrap();
        let victim = cache.ensure(&[3], Phase::Decode, |_| Ok(())).unwrap()[0];
        assert_eq!(
            victim,
            if phase == Phase::Prefill {
                wide[0]
            } else {
                older
            }
        );
    }
}

#[test]
fn failed_second_chunk_releases_every_destination_and_keeps_hits() {
    let mut cache = ExpertSlots::new(7, 4, 2).unwrap();
    let initial = cache.ensure(&[0, 1, 2], Phase::Decode, |_| Ok(())).unwrap();
    let ids = [3, 4, 5, 0];
    let mut attempted = Vec::new();
    let result = cache.ensure(&ids, Phase::Decode, |batch| {
        attempted.extend_from_slice(batch);
        if batch.len() == 1 {
            Err(StorageError::Cancelled)
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(StorageError::Cancelled)));
    assert_eq!(attempted.len(), 3);
    assert_eq!(
        cache.ensure(&[0], Phase::Decode, |_| panic!()).unwrap(),
        [initial[0]]
    );
    let mut retry = Vec::new();
    let result = cache
        .ensure(&ids, Phase::Decode, |batch| {
            retry.extend_from_slice(batch);
            Ok(())
        })
        .unwrap();
    assert_eq!(retry, attempted);
    assert_eq!(result[3], initial[0]);
    let mut reread = Vec::new();
    cache
        .ensure(&[1, 2], Phase::Decode, |batch| {
            reread.extend(batch.iter().map(|f| f.expert));
            Ok(())
        })
        .unwrap();
    assert_eq!(reread, [1, 2]);
}

#[test]
fn malformed_routes_do_not_displace_valid_entries() {
    for (experts, capacity, limit) in [(0, 1, 1), (4, 0, 1), (4, 5, 2), (4, 2, 0)] {
        assert!(ExpertSlots::new(experts, capacity, limit).is_err());
    }
    let mut cache = ExpertSlots::new(4, 2, 1).unwrap();
    let slots = cache.ensure(&[2, 3], Phase::Decode, |_| Ok(())).unwrap();
    for route in [&[0, 1, 2][..], &[1, 4]] {
        assert!(cache.ensure(route, Phase::Decode, |_| panic!()).is_err());
    }
    assert_eq!(
        cache.ensure(&[2, 3], Phase::Decode, |_| panic!()).unwrap(),
        slots
    );
}

#[test]
fn corrupt_expert_is_reloaded_before_publication() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"headAAAABBBB").unwrap();
    let source = FileStorageBackend::open(file.path()).unwrap();
    let mut cache = ExpertSlots::new(2, 2, 2).unwrap();
    let mut buffers = [[0; 4]; 2];
    for corrupt in [true, false] {
        let result = cache.ensure(&[1, 0], Phase::Decode, |batch| {
            assert_eq!(batch.len(), 2);
            let mut slices: Vec<_> = buffers
                .iter_mut()
                .enumerate()
                .map(|(slot, destination)| {
                    let id = batch.iter().find(|f| f.slot == slot).unwrap().expert;
                    let expected = if id == 0 { b"AAAA" } else { b"BBBB" };
                    ExpertSlice {
                        source: &source,
                        offset: 4 + 4 * id as u64,
                        crc32: crc32fast::hash(expected) ^ u32::from(corrupt && id == 0),
                        destination,
                    }
                })
                .collect();
            read_checked(&mut slices)
        });
        if corrupt {
            assert!(matches!(result, Err(StorageError::IoError(_))));
        } else {
            let slots = result.unwrap();
            assert_eq!(&buffers[slots[0]], b"BBBB");
            assert_eq!(&buffers[slots[1]], b"AAAA");
        }
    }
}

#[test]
fn invalid_extent_stops_the_batch_before_any_write() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"ABC").unwrap();
    let source = FileStorageBackend::open(file.path()).unwrap();
    for offset in [3, u64::MAX] {
        let mut first = [0];
        let mut second = [0];
        let result = read_checked(&mut [
            ExpertSlice {
                source: &source,
                offset: 0,
                crc32: crc32fast::hash(b"A"),
                destination: &mut first,
            },
            ExpertSlice {
                source: &source,
                offset,
                crc32: 0,
                destination: &mut second,
            },
        ]);
        assert!(matches!(result, Err(StorageError::InvalidAlignment(_))));
        assert_eq!(first, [0]);
    }
}

#[cfg(all(feature = "metal-native", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_reads_disjoint_slices_across_ring_slots() {
    use apxinf_storage::{Geometry, MetalStorageBackend};

    let bytes: Vec<_> = (0..256 * 1024).map(|i| (i % 251) as u8).collect();
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    file.flush().unwrap();
    let source = MetalStorageBackend::open(
        file.path(),
        Geometry {
            slot_bytes: 64 * 1024,
            slot_count: 2,
            max_loads_per_batch: 8,
        },
    )
    .unwrap();
    let mut first = vec![0; 96 * 1024];
    let mut second = vec![0; 16 * 1024];
    let start = 128 * 1024;
    let weights = &bytes[start..start + first.len()];
    let scales = &bytes[..second.len()];
    read_checked(&mut [
        ExpertSlice {
            source: &source,
            offset: start as u64,
            crc32: crc32fast::hash(weights),
            destination: &mut first,
        },
        ExpertSlice {
            source: &source,
            offset: 0,
            crc32: crc32fast::hash(scales),
            destination: &mut second,
        },
    ])
    .unwrap();
    assert_eq!(first, weights);
    assert_eq!(second, scales);
}
