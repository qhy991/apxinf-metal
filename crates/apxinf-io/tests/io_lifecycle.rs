#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

//! Lifecycle tests for the ring, its generations, and the reuse gate. Each
//! test asserts the required effect (loaded bytes, the next submit still
//! working), not an implementation detail.

use std::path::PathBuf;

use apxinf_io::{bench, Engine, Extent, Geometry, IoError, Lease, SlotView};

const PATTERN: u64 = 251;

fn pattern_byte(offset: u64) -> u8 {
    (offset % PATTERN) as u8
}

fn pattern_fill(dst: &mut [u8], base: u64) {
    for (i, b) in dst.iter_mut().enumerate() {
        *b = pattern_byte(base + i as u64);
    }
}

/// Write `bytes` of the `offset % 251` pattern to a new temp file, in 1 MiB
/// chunks so a multi-GiB file does not need multi-GiB of RAM.
fn write_pattern_file(name: &str, bytes: u64) -> PathBuf {
    let path = std::env::temp_dir().join(name);
    let file = std::fs::File::create(&path).expect("create pattern file");
    use std::io::Write;
    let mut w = std::io::BufWriter::new(file);
    let chunk = 1usize << 20;
    let mut buf = vec![0u8; chunk];
    let mut written: u64 = 0;
    while written < bytes {
        let n = ((bytes - written) as usize).min(chunk);
        pattern_fill(&mut buf[..n], written);
        w.write_all(&buf[..n]).expect("write pattern");
        written += n as u64;
    }
    w.flush().expect("flush pattern");
    path
}

fn geometry(slot_bytes: u64, slot_count: u32, max_loads: u32) -> Geometry {
    Geometry {
        slot_bytes,
        slot_count,
        max_loads_per_batch: max_loads,
    }
}

unsafe fn first_byte(view: SlotView) -> u8 {
    *bench::contents(view.buffer())
}

fn verify(view: SlotView, file_offset: u64, len: u64) {
    let base = bench::contents(view.buffer());
    for i in 0..len {
        let got = unsafe { *base.add(i as usize) };
        assert_eq!(
            got,
            pattern_byte(file_offset + i),
            "slot byte {i} want {} got {got}",
            pattern_byte(file_offset + i)
        );
    }
}

/// Unit 1 seam check: a real file, one 16 KiB block, bytes exact.
#[test]
fn seam_reads_one_verified_block() {
    let path = write_pattern_file("apxinf-io-seam.bin", 1 << 20);
    let mut io = Engine::open(&path, geometry(64 * 1024, 2, 8)).expect("open");
    let block = 16 * 1024u64;
    let lease = io.submit(&[Extent::new(block, 0, block)]).expect("submit");
    let view = io.slot_view(&lease);
    lease.wait().expect("wait");
    assert_eq!(unsafe { first_byte(view) }, pattern_byte(block));
    verify(view, block, block);
    println!(
        "seam ok: first byte {} (expected {})",
        unsafe { first_byte(view) },
        pattern_byte(block)
    );
}

#[test]
fn short_file_extent_is_rejected_before_io() {
    let path = write_pattern_file("apxinf-io-short.bin", 64 * 1024);
    let mut io = Engine::open(&path, geometry(64 * 1024, 2, 8)).unwrap();
    // file_len is 64 KiB; the last 4 KiB block would run off the end.
    let err = io.submit(&[Extent::new(63 * 1024, 0, 4 * 1024)]).unwrap_err();
    assert!(matches!(err, IoError::InvalidExtent(_)), "got {err:?}");
    // The ring is untouched: a valid submit still reads the right bytes.
    let lease = io.submit(&[Extent::new(0, 0, 16 * 1024)]).unwrap();
    let view = io.slot_view(&lease);
    lease.wait().unwrap();
    verify(view, 0, 16 * 1024);
}

#[test]
fn destination_span_beyond_the_slot_is_rejected() {
    let path = write_pattern_file("apxinf-io-dst.bin", 64 * 1024);
    let mut io = Engine::open(&path, geometry(16 * 1024, 2, 8)).unwrap();
    let err = io.submit(&[Extent::new(0, 16 * 1024, 1024)]).unwrap_err();
    assert!(matches!(err, IoError::InvalidExtent(_)), "got {err:?}");
}

#[test]
fn overlapping_destinations_are_rejected() {
    let path = write_pattern_file("apxinf-io-overlap.bin", 64 * 1024);
    let mut io = Engine::open(&path, geometry(64 * 1024, 2, 8)).unwrap();
    let err = io
        .submit(&[Extent::new(0, 0, 8 * 1024), Extent::new(8 * 1024, 4 * 1024, 8 * 1024)])
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidExtent(_)), "got {err:?}");
}

#[test]
fn repeated_identical_submits_both_land() {
    let path = write_pattern_file("apxinf-io-repeat.bin", 64 * 1024);
    let mut io = Engine::open(&path, geometry(16 * 1024, 2, 8)).unwrap();
    let a = io.submit(&[Extent::new(4 * 1024, 0, 16 * 1024)]).unwrap();
    let b = io.submit(&[Extent::new(4 * 1024, 0, 16 * 1024)]).unwrap();
    let va = io.slot_view(&a);
    let vb = io.slot_view(&b);
    a.wait().unwrap();
    b.wait().unwrap();
    verify(va, 4 * 1024, 16 * 1024);
    verify(vb, 4 * 1024, 16 * 1024);
}

#[test]
fn cancel_reclaims_the_slot_for_the_next_generation() {
    let path = write_pattern_file("apxinf-io-cancel.bin", 1 << 20);
    let mut io = Engine::open(&path, geometry(64 * 1024, 1, 8)).unwrap();
    let lease = io.submit(&[Extent::new(0, 0, 16 * 1024)]).unwrap();
    io.cancel(lease).unwrap();
    // The one slot must come back and serve a correct load.
    let next: Lease = io.submit(&[Extent::new(16 * 1024, 0, 16 * 1024)]).unwrap();
    let view = io.slot_view(&next);
    next.wait().unwrap();
    verify(view, 16 * 1024, 16 * 1024);
}

#[test]
fn dropping_an_unconsumed_lease_does_not_wedge_the_next_generation() {
    let path = write_pattern_file("apxinf-io-drop.bin", 1 << 20);
    let mut io = Engine::open(&path, geometry(64 * 1024, 1, 8)).unwrap();
    {
        let _dropped = io.submit(&[Extent::new(0, 0, 16 * 1024)]).unwrap();
        // Dropped without wait or recycle; Drop cancels and reclaims the slot.
    }
    let next: Lease = io.submit(&[Extent::new(32 * 1024, 0, 16 * 1024)]).unwrap();
    let view = io.slot_view(&next);
    next.wait().unwrap();
    verify(view, 32 * 1024, 16 * 1024);
}

/// The Metal driver serves only the first sixteen IO command queues a process
/// creates; a queue opened per engine would leave every engine past the
/// sixteenth unable to complete a load. More engines than that in one process
/// must each still read correct bytes.
#[test]
fn many_engines_in_one_process_stay_live() {
    let path = write_pattern_file("apxinf-io-many.bin", 1 << 20);
    for i in 0..20u64 {
        let mut io = Engine::open(&path, geometry(64 * 1024, 2, 8)).unwrap();
        let base = i * 16 * 1024;
        let lease = io.submit(&[Extent::new(base % (1 << 20), 0, 16 * 1024)]).unwrap();
        let view = io.slot_view(&lease);
        lease.wait().unwrap();
        verify(view, base % (1 << 20), 16 * 1024);
    }
}

#[test]
fn two_engines_on_the_same_path_are_independent() {
    let path = write_pattern_file("apxinf-io-two.bin", 1 << 20);
    let mut a = Engine::open(&path, geometry(64 * 1024, 2, 8)).unwrap();
    let mut b = Engine::open(&path, geometry(64 * 1024, 2, 8)).unwrap();
    let la = a.submit(&[Extent::new(0, 0, 16 * 1024)]).unwrap();
    let lb = b.submit(&[Extent::new(64 * 1024, 0, 16 * 1024)]).unwrap();
    let va = a.slot_view(&la);
    let vb = b.slot_view(&lb);
    la.wait().unwrap();
    lb.wait().unwrap();
    verify(va, 0, 16 * 1024);
    verify(vb, 64 * 1024, 16 * 1024);
}

#[test]
fn ring_depth_sweep_verifies_every_chunk() {
    let chunk = 16 * 1024u64;
    let total = (1u64 << 20) / chunk;
    let path = write_pattern_file("apxinf-io-depth.bin", 1 << 20);
    for depth in 1..=8u32 {
        let mut io = Engine::open(&path, geometry(chunk * 4, depth, 8)).unwrap();
        let mut off = 0u64;
        while off < total * chunk {
            let mut batch: Vec<(Lease, SlotView, u64)> = Vec::new();
            for _ in 0..depth {
                if off >= total * chunk {
                    break;
                }
                let lease = io.submit(&[Extent::new(off, 0, chunk)]).unwrap();
                let view = io.slot_view(&lease);
                batch.push((lease, view, off));
                off += chunk;
            }
            for (lease, view, base) in batch {
                lease.wait().unwrap();
                verify(view, base, chunk);
            }
        }
    }
}

#[test]
fn open_succeeds_on_a_file_shorter_than_4kib() {
    // A 2 KiB file is shorter than the queue self-test's probe read; opening it
    // must still succeed, and a short extent must round-trip with exact bytes.
    let path = write_pattern_file("apxinf-io-tiny.bin", 2 * 1024);
    let mut io = Engine::open(&path, geometry(16 * 1024, 2, 8)).expect("open 2 KiB file");
    let lease = io.submit(&[Extent::new(0, 0, 2 * 1024)]).expect("submit");
    let view = io.slot_view(&lease);
    lease.wait().expect("wait");
    verify(view, 0, 2 * 1024);
}
