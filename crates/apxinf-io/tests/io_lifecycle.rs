#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

//! Lifecycle tests for the ring, its generations, and the reuse gate. Each
//! test asserts the required effect (loaded bytes, the next submit still
//! working), not an implementation detail.

use std::path::PathBuf;

use apxinf_io::{bench, Engine, Extent, Geometry, Priority, SlotView};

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
        priority: Priority::Normal,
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
