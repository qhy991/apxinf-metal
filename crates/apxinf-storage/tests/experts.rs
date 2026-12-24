#![cfg(feature = "expert-cache")]

use apxinf_storage::{
    experts::{
        allocate_layer_capacities, read_checked, read_unchecked, ExpertSlice, ExpertSlots, Phase,
        RouteSlot,
    },
    open_storage, DirectFileBackend, FileStorageBackend, StorageError, StorageKind,
};
use std::cell::RefCell;
use std::collections::HashSet;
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
fn split_overlap_invokes_hits_before_fills_on_disjoint_slots() {
    let mut cache = ExpertSlots::new(8, 4, 4).unwrap();
    let warm = cache.ensure(&[0, 1, 2, 3], Phase::Decode, |_| Ok(())).unwrap();
    let events = RefCell::new(Vec::new());
    let mut hit_slots = HashSet::new();
    let mut fill_slots = HashSet::new();

    // Route has hits at indices 0, 2, 4 (experts 0, 2, 0) and misses at 1, 3, 5 (experts 4, 5, 4).
    let split = cache
        .ensure_split(
            &[0, 4, 2, 5, 0, 4],
            Phase::Decode,
            |hits| {
                events.borrow_mut().push("hits");
                for &RouteSlot { slot, .. } in hits {
                    hit_slots.insert(slot);
                }
            },
            |batch| {
                events.borrow_mut().push("fill");
                for fill in batch {
                    fill_slots.insert(fill.slot);
                }
                Ok(())
            },
        )
        .unwrap();

    assert_eq!(*events.borrow(), ["hits", "fill"]);
    assert!(hit_slots.is_disjoint(&fill_slots));
    assert_eq!(
        split.hits,
        [
            RouteSlot {
                index: 0,
                slot: warm[0]
            },
            RouteSlot {
                index: 2,
                slot: warm[2]
            },
            RouteSlot {
                index: 4,
                slot: warm[0]
            },
        ]
    );
    assert_eq!(split.misses.len(), 3);
    // Repeated miss expert 4 at indices 1 and 5 shares one newly filled slot.
    assert_eq!(split.misses[0].index, 1);
    assert_eq!(split.misses[2].index, 5);
    assert_eq!(split.misses[0].slot, split.misses[2].slot);
    // Reassembling hits + misses reproduces `split.slots` exactly.
    let mut rebuilt = vec![usize::MAX; 6];
    for r in split.hits.iter().chain(split.misses.iter()) {
        rebuilt[r.index] = r.slot;
    }
    assert_eq!(rebuilt, split.slots);
}

#[test]
fn allocate_layer_capacities_conserves_budget_and_bounds() {
    let weights = [
        186.0, 181.0, 141.0, 154.0, 139.0, 131.0, 101.0, 106.0, 112.0, 107.0, 104.0, 129.0, 131.0,
        145.0, 114.0, 176.0,
    ];
    let total = 80 * weights.len();
    let caps = allocate_layer_capacities(&weights, total, 40, 128).unwrap();
    assert_eq!(caps.len(), weights.len());
    assert_eq!(caps.iter().sum::<usize>(), total);
    assert!(caps.iter().all(|&c| (40..=128).contains(&c)));
    // Highest-entropy layer gets strictly more slots than lowest-entropy layer.
    assert!(caps[0] > caps[6]);

    // Invalid parameter checks.
    assert!(allocate_layer_capacities(&[], 40, 40, 80).is_err());
    assert!(allocate_layer_capacities(&[1.0, 0.0], 80, 40, 80).is_err());
    assert!(allocate_layer_capacities(&[1.0, f64::NAN], 80, 40, 80).is_err());
    assert!(allocate_layer_capacities(&[1.0, 2.0], 60, 40, 80).is_err());
    assert!(allocate_layer_capacities(&[1.0, 2.0], 200, 40, 80).is_err());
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
fn read_unchecked_skips_crc_but_keeps_bounds_and_exact_bytes() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"0123456789ABCDEF").unwrap();
    let source = DirectFileBackend::open(file.path()).unwrap();
    let mut a = [0u8; 6];
    let mut b = [0u8; 5];
    read_unchecked(&mut [
        ExpertSlice {
            source: &source,
            offset: 2,
            crc32: 0xDEAD_BEEF, // deliberately bogus; unchecked path ignores CRC
            destination: &mut a,
        },
        ExpertSlice {
            source: &source,
            offset: 11,
            crc32: 0,
            destination: &mut b,
        },
    ])
    .unwrap();
    assert_eq!(&a, b"234567");
    assert_eq!(&b, b"BCDEF");

    // Out-of-bounds must still fail before writing.
    let mut c = [0xAA; 4];
    let err = read_unchecked(&mut [ExpertSlice {
        source: &source,
        offset: 14,
        crc32: 0,
        destination: &mut c,
    }]);
    assert!(matches!(err, Err(StorageError::InvalidAlignment(_))));
    assert_eq!(c, [0xAA; 4]);
}

#[test]
fn direct_file_backend_reads_aligned_unaligned_and_multichunk_extents() {
    // 5 MiB + 137 bytes to exercise multi-chunk bounce reads, tail clamping, and 4K alignment.
    let total_len = 5 * 1024 * 1024 + 137;
    let payload: Vec<u8> = (0..total_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&payload).unwrap();
    file.flush().unwrap();

    let backend = open_storage(file.path(), StorageKind::Direct).unwrap();
    assert_eq!(backend.file_len(), total_len as u64);
    assert!(matches!(
        backend.prefetch(0, 4096),
        Err(StorageError::Unavailable)
    ));

    // 1. 4 KiB-aligned offset and length.
    let mut aligned = vec![0u8; 64 * 1024];
    assert_eq!(backend.read(4096, &mut aligned).unwrap(), aligned.len());
    assert_eq!(aligned, &payload[4096..4096 + 64 * 1024]);

    // 2. Unaligned offset and multi-chunk (> 2 MiB) read spanning near EOF.
    let off = 2 * 1024 * 1024 + 333;
    let len = total_len - off;
    let mut unaligned = vec![0u8; len];
    assert_eq!(backend.read(off as u64, &mut unaligned).unwrap(), len);
    assert_eq!(unaligned, &payload[off..]);

    // 3. Zero-length read at EOF succeeds; past EOF fails.
    assert_eq!(backend.read(total_len as u64, &mut []).unwrap(), 0);
    let mut one = [0u8; 1];
    assert!(matches!(
        backend.read(total_len as u64, &mut one),
        Err(StorageError::InvalidAlignment(_))
    ));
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
