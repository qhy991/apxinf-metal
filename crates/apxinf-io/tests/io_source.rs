#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

//! Unit 4 check: a Metal kernel writes `[count][page_id...]` into the engine's
//! index buffer and signals; the submitter thread expands the ids through the
//! page table into loads; the pages must land at their predicted slot offsets
//! and verify byte-exact.

use std::path::PathBuf;

use apxinf_io::{bench, DeviceSource, DeviceSourceConfig, Engine, Geometry, MetalBuffer, PageTable, SlotView};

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
    let mut step = source.next_step().unwrap();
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

/// Write `[count][id]` with no stride, so a caller picks exactly which page ids
/// the step selects. Used to push an out-of-range id at the engine.
const WRITE_IDS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void write_ids(device uint64_t *out [[buffer(0)]],
                      constant uint &count [[buffer(1)]],
                      constant uint &first [[buffer(2)]],
                      constant uint &second [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    out[0] = (uint64_t)count;
    out[1] = (uint64_t)first;
    if (count > 1) out[2] = (uint64_t)second;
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
    let out_view = out.metal_buffer();

    let modulus = (eng.file_len() / PAGE_BYTES) as u32; // 256 pages in a 1 MiB file

    for round in 0..3u32 {
        let view = one_round(&mut source, &queue, &select, &touch, out_view, modulus);
        assert!(
            verify_pages(view, 0, CAPACITY, modulus),
            "round {round}: pages not at predicted offsets"
        );
    }
}

fn open_source_engine(name: &str) -> Engine {
    let path = write_pattern_file(name, 1 << 20);
    let slot_bytes = PAGE_BYTES * CAPACITY as u64;
    let eng = Engine::open(
        &path,
        Geometry {
            slot_bytes,
            slot_count: 2,
            max_loads_per_batch: CAPACITY,
        },
    )
    .unwrap();
    eng
}

fn bind_source(eng: &mut Engine) -> DeviceSource {
    eng.bind_device_source(DeviceSourceConfig {
        index_capacity: CAPACITY,
        page_table: PageTable {
            base_offset: 0,
            page_bytes: PAGE_BYTES,
        },
    })
    .unwrap()
}

/// A GPU-written page id past the end of the file must fail loudly with a
/// diagnosable error naming the page, never load garbage or hang. The device
/// path skips the CPU extent validation, so the submitter itself is the only
/// guard.
#[test]
fn out_of_range_page_id_fails_loudly() {
    use apxinf_io::{IoError, RoundStatus};

    let mut eng = open_source_engine("apxinf-io-badid.bin");
    let mut source = bind_source(&mut eng);
    let queue = bench::new_queue(&eng);
    let write_ids = bench::compile_msl(&eng, WRITE_IDS_MSL, "write_ids").unwrap();
    let touch = bench::compile_msl(&eng, TOUCH_MSL, "touch").unwrap();
    let out = bench::new_buffer(&eng, 4096);
    let out_view = out.metal_buffer();

    let modulus = (eng.file_len() / PAGE_BYTES) as u32; // 256 pages
    let bad_page = modulus + 17; // computed file span is past file_len

    let mut step = source.next_step().unwrap();
    let view = step.slot_view();
    let index = step.index_buffer();

    let sel = queue.command_buffer();
    // [count=1][id0=bad_page]: id0 is the only page this step selects.
    bench::dispatch(sel, &write_ids, &[index], &[1, bad_page, 0], [1, 1, 1], [1, 1, 1]);
    step.encode_signal(sel);
    bench::commit(sel);
    bench::wait(sel);

    let attn = queue.command_buffer();
    step.awaits().encode_wait(attn);
    bench::dispatch(attn, &touch, &[view.buffer(), out_view], &[], [1, 1, 1], [1, 1, 1]);
    let id = step.id();
    step.recycle_on(attn).unwrap();
    bench::commit(attn);
    // The command buffer already encodes wait(fill[0], gen); it completes only
    // because the failed step's fill was CPU-signalled on the error path.
    bench::wait(attn);

    assert_eq!(
        eng.round_status(&id).unwrap(),
        RoundStatus::Failed,
        "an out-of-range page must fail the round"
    );
    let err = eng.lease_error(&id).expect("a failed round carries an error");
    match err {
        IoError::Device(msg) => assert!(
            msg.contains(&bad_page.to_string()),
            "error must name the offending page id {bad_page}, got {msg}"
        ),
        other => panic!("expected Device, got {other:?}"),
    }
    // The failed step sticks until reset; the next step agrees, and a CPU
    // submit agrees too.
    match source.next_step() {
        Err(IoError::Device(_)) => {}
        Err(other) => panic!("expected sticky Device error, got {other:?}"),
        Ok(_) => panic!("expected sticky Device error, got a step"),
    }
    match eng.submit(&[apxinf_io::Extent::new(0, 0, PAGE_BYTES)]) {
        Err(IoError::Device(_)) => {}
        other => panic!("expected sticky Device error from submit, got {other:?}"),
    }
}

/// A step whose selection signal was encoded but whose command buffer is never
/// committed must not stall the submitter behind it: a later step's normal
/// round must still land its pages.
#[test]
fn signalled_but_never_committed_drop_does_not_stall_later_steps() {
    let mut eng = open_source_engine("apxinf-io-stall.bin");
    let mut source = bind_source(&mut eng);
    let queue = bench::new_queue(&eng);
    let select = bench::compile_msl(&eng, SELECT_MSL, "select").unwrap();
    let touch = bench::compile_msl(&eng, TOUCH_MSL, "touch").unwrap();
    let out = bench::new_buffer(&eng, 4096);
    let out_view = out.metal_buffer();
    let modulus = (eng.file_len() / PAGE_BYTES) as u32;

    // Encode the signal, then drop the step without committing the command
    // buffer: nothing on the GPU ever bumps the event.
    {
        let mut step = source.next_step().unwrap();
        let sel = queue.command_buffer();
        bench::dispatch(sel, &select, &[step.index_buffer()], &[CAPACITY, STRIDE, modulus], [1, 1, 1], [1, 1, 1]);
        step.encode_signal(sel);
        drop(step);
    }

    // The next step must proceed normally; if the dropped entry still pins the
    // submitter this round never lands its pages.
    let view = one_round(&mut source, &queue, &select, &touch, out_view, modulus);
    assert!(
        verify_pages(view, 0, CAPACITY, modulus),
        "pages must land after a signalled-but-dropped step"
    );
}

/// Two steps leased, only the second's selection signalled. The first step's
/// index buffer holds garbage from a previous round of the same slot; if a
/// single dense select counter let the second step's signal release the first
/// step's wait, the first step would load from that stale count. With per-slot
/// generation-keyed events the first step's loads must not start, so its round
/// stays Pending even though a later step's selection was signalled. (The
/// submitter is FIFO, so the second step's own loads cannot overtake the
/// pending first step; the assertion is about the first step, not the second.)
#[test]
fn later_signal_does_not_release_earlier_steps_wait() {
    use apxinf_io::RoundStatus;

    let mut eng = open_source_engine("apxinf-io-order.bin");
    let mut source = bind_source(&mut eng);
    let queue = bench::new_queue(&eng);
    let write_ids = bench::compile_msl(&eng, WRITE_IDS_MSL, "write_ids").unwrap();
    let modulus = (eng.file_len() / PAGE_BYTES) as u32;

    // Lease two steps (slots 0 and 1). Signal only the second. The first step's
    // index buffer holds a stale round's bytes; a shared dense select counter
    // would let the second step's signal release the first step's wait and read
    // those bytes as its count.
    let first = source.next_step().unwrap();
    let first_id = first.id();
    let mut second = source.next_step().unwrap();

    let sel2 = queue.command_buffer();
    bench::dispatch(sel2, &write_ids, &[second.index_buffer()], &[1, 5, 0], [1, 1, 1], [1, 1, 1]);
    second.encode_signal(sel2);
    bench::commit(sel2);
    bench::wait(sel2);

    // The first step is still pending: the second step's signal must not have
    // released its wait and started loads from its stale index buffer. Under a
    // shared counter this read would already be Complete with garbage.
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(
        eng.round_status(&first_id).unwrap(),
        RoundStatus::Pending,
        "an unsignalled first step must stay pending behind a later step's signal"
    );
    // Dropping the first step releases its queue entry so the engine tears down
    // cleanly; the second step's own recycle is encoded in the normal path.
    let second_id = second.id();
    drop(first);
    drop(second);
    let _ = (first_id, second_id, modulus);
}

/// `recycle_on` before `encode_signal` must be an error naming the problem, not
/// a silent wedge of the submitter's queue.
#[test]
fn recycle_before_signal_is_an_error_not_a_hang() {
    use apxinf_io::IoError;

    let mut eng = open_source_engine("apxinf-io-recycle.bin");
    let mut source = bind_source(&mut eng);
    let queue = bench::new_queue(&eng);

    let step = source.next_step().unwrap();
    let attn = queue.command_buffer();
    step.awaits().encode_wait(attn);
    let err = step.check_recyclable().unwrap_err();
    assert!(
        matches!(err, IoError::Config(ref m) if m.contains("selection signal")),
        "expected Config naming the missing signal, got {err:?}"
    );
    // The step is still ours to drop; dropping must not wedge the next lease.
    drop(step);
}
