#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

//! Unit 4 check: a Metal kernel writes `[count][page_id...]` into the engine's
//! index buffer and signals; the submitter thread expands the ids through the
//! page table into loads; the pages must land at their predicted slot offsets
//! and verify byte-exact.

use std::path::PathBuf;

use apxinf_io::{bench, DeviceSource, DeviceSourceConfig, Engine, Geometry, MetalBuffer, PageTable, Priority, SlotView};

/// One device-selected round: write count+ids, signal, let the submitter load,
/// wait on the fill in an attention command buffer, release. Returns the slot
/// view so the caller can verify it after the round completes.
fn one_round(
    source: &mut DeviceSource,
    queue: &bench::Queue,
    select: &bench::Pipeline,
    touch: &bench::Pipeline,
    out: MetalBuffer,
    modulus: u32,
) -> SlotView {
    let step = source.next_step().unwrap();
    let view = step.slot_view();
    let index = step.index_buffer();

    let sel = queue.command_buffer();
    bench::dispatch(sel, select, &[index], &[CAPACITY, STRIDE, modulus], [1, 1, 1], [1, 1, 1]);
    step.encode_signal(sel);
    bench::commit(sel);
    bench::wait(sel);

    let attn = queue.command_buffer();
    step.awaits().encode_wait(attn);
    bench::dispatch(attn, touch, &[view.buffer(), out], &[], [1, 1, 1], [1, 1, 1]);
    step.recycle_on(attn).unwrap();
    bench::commit(attn);
    bench::wait(attn);
    view
}

const PATTERN: u64 = 251;
const PAGE_BYTES: u64 = 4096;
const CAPACITY: u32 = 16;
const STRIDE: u32 = 7;

const SELECT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void select(device uint64_t *out [[buffer(0)]],
                  constant uint &count [[buffer(1)]],
                  constant uint &stride [[buffer(2)]],
                  constant uint &modulus [[buffer(3)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    out[0] = (uint64_t)count;
    for (uint i = 0; i < count; ++i) out[1 + i] = (uint64_t)((i * stride) % modulus);
}
"#;

const TOUCH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void touch(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid == 0) dst[0] = src[0];
}
"#;

fn pattern_byte(offset: u64) -> u8 {
    (offset % PATTERN) as u8
}

fn write_pattern_file(name: &str, bytes: u64) -> PathBuf {
    let path = std::env::temp_dir().join(name);
    let mut buf = vec![0u8; bytes as usize];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = pattern_byte(i as u64);
    }
    std::fs::write(&path, &buf).expect("write pattern file");
    path
}

fn page_id(k: u32, modulus: u32) -> u32 {
    (k * STRIDE) % modulus
}

/// Every predicted page must be present in the slot at `k * PAGE_BYTES`.
fn verify_pages(view: SlotView, base_offset: u64, count: u32, modulus: u32) -> bool {
    let base = bench::contents(view.buffer());
    for k in 0..count {
        let file_off = base_offset + page_id(k, modulus) as u64 * PAGE_BYTES;
        for j in 0..PAGE_BYTES {
            let got = unsafe { *base.add((k as usize) * PAGE_BYTES as usize + j as usize) };
            if got != pattern_byte(file_off + j) {
                eprintln!(
                    "page {k} byte {j}: want {} got {got} (file offset {})",
                    pattern_byte(file_off + j),
                    file_off + j
                );
                return false;
            }
        }
    }
    true
}

#[test]
fn device_source_lands_pages_at_predicted_offsets() {
    let path = write_pattern_file("apxinf-io-source.bin", 1 << 20);
    let slot_bytes = PAGE_BYTES * CAPACITY as u64;
    let mut eng = Engine::open(
        &path,
        Geometry {
            slot_bytes,
            slot_count: 2,
            max_loads_per_batch: CAPACITY,
            priority: Priority::Normal,
        },
    )
    .unwrap();

    let cfg = DeviceSourceConfig {
        index_capacity: CAPACITY,
        page_table: PageTable {
            base_offset: 0,
            page_bytes: PAGE_BYTES,
        },
    };
    let mut source = eng.bind_device_source(cfg).unwrap();
    let queue = bench::new_queue(&eng);
    // A per-run nonce defeats the shader cache so every run pays the cold
    // compile, which is the regime the failure appears in.
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let select_src = format!("// nonce {nonce}\n{SELECT_MSL}");
    let touch_src = format!("// nonce {nonce}\n{TOUCH_MSL}");
    let select = bench::compile_msl(&eng, &select_src, "select").unwrap();
    let touch = bench::compile_msl(&eng, &touch_src, "touch").unwrap();
    let out = bench::new_buffer(&eng, 4096);
    let out_view = MetalBuffer::from_raw(out.raw());

    let modulus = (eng.file_len() / PAGE_BYTES) as u32; // 256 pages in a 1 MiB file

    for round in 0..3u32 {
        let view = one_round(&mut source, &queue, &select, &touch, out_view, modulus);
        assert!(
            verify_pages(view, 0, CAPACITY, modulus),
            "round {round}: pages not at predicted offsets"
        );
    }
}
