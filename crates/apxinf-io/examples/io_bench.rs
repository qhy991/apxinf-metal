//! The benchmark-honesty harness and the end-to-end smoke test.
//!
//! The page cache cannot be dropped on this machine, so a number is only
//! trustworthy when a cached byte cannot enter it and contamination would be
//! visible if it did. This harness therefore refuses a file smaller than 1.5x
//! RAM, reads each region once, proves the page cache is active with a canary,
//! trips when a read phase beats the device ceiling, verifies content in every
//! phase, reports the minimum of repeated io-only runs, and prints the overlap
//! numbers together with a raw single-shot control.
//!
//!   io_bench --prepare            write the pattern file once and exit
//!   io_bench                      the overlap run
//!   io_bench --single-shot        the raw MTLIO control beside the engine
//!   io_bench --file <path>        override the default file
//!
//! Every number printed here comes from a run on this machine.

#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use apxinf_io::{bench, Engine, Extent, Geometry, MetalBuffer, Priority, SlotView};

const DEFAULT_PATH: &str = "/var/tmp/apxinf-io-bench.bin";
/// 4 MiB is where MTLIO reaches the device ceiling; 16 KiB is the sparse-page
/// case the engine must not regress.
const CHUNK: u64 = 4 << 20;
const SPARSE: u64 = 16 << 10;
const PATTERN: u64 = 251;
/// The measured device ceiling is ~3.5 GB/s; a read phase faster than this is
/// measuring RAM, not the SSD.
const CEILING_TRIPWIRE: f64 = 3.85;
const CANARY_BYTES: u64 = 64 << 20;
/// 1 GiB per io phase; the file holds far more, so phases never share a byte.
const PHASE_CHUNKS: u64 = 256;
const RING: u32 = 4;
/// Tuned so one burn dispatch costs about what one 4 MiB load costs, which is
/// what makes overlap measurable rather than one side dominating.
const BURN_ITERS: u32 = 8;

fn pattern_byte(offset: u64) -> u8 {
    (offset % PATTERN) as u8
}

fn hw_memsize() -> u64 {
    let out = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .expect("sysctl hw.memsize");
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .expect("parse hw.memsize")
}

/// A monotonic allocator of disjoint file regions. No byte is handed out twice.
struct Regions {
    next: u64,
}

impl Regions {
    fn new(start: u64) -> Regions {
        Regions { next: start }
    }
    fn alloc(&mut self, bytes: u64) -> u64 {
        let base = self.next;
        self.next += bytes;
        base
    }
}

fn write_pattern(path: &str, bytes: u64) {
    let file = std::fs::File::create(path).expect("create benchmark file");
    let mut w = std::io::BufWriter::new(file);
    let step = 1usize << 20;
    let mut buf = vec![0u8; step];
    let mut written: u64 = 0;
    while written < bytes {
        let n = ((bytes - written) as usize).min(step);
        for (i, b) in buf[..n].iter_mut().enumerate() {
            *b = pattern_byte(written + i as u64);
        }
        w.write_all(&buf[..n]).expect("write pattern");
        written += n as u64;
        if written % (4 << 30) == 0 {
            eprintln!("prepared {:.1} GiB", written as f64 / (1u64 << 30) as f64);
        }
    }
    w.flush().expect("flush");
    eprintln!("prepared {path}: {:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
}

/// Eight consecutive pattern bytes packed little-endian, indexed by the phase
/// `offset % 251`. One table lookup replaces eight modulo operations per word.
fn exp_table() -> &'static [u64; PATTERN as usize] {
    static T: std::sync::OnceLock<[u64; PATTERN as usize]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u64; PATTERN as usize];
        for (s, slot) in t.iter_mut().enumerate() {
            let mut v = 0u64;
            for k in 0..8u64 {
                v |= ((s as u64 + k) % PATTERN) << (8 * k);
            }
            *slot = v;
        }
        t
    })
}

/// Compare a chunk against the pattern word-at-a-time. The byte loop this
/// replaces spent more time than the IO it was checking, enough to hide overlap.
fn verify(buf: MetalBuffer, file_offset: u64, len: u64) -> bool {
    let exp = exp_table();
    let base = bench::contents(buf);
    let words = base as *const u64;
    let mut i: u64 = 0;
    while i + 8 <= len {
        let got = unsafe { *words.add((i / 8) as usize) };
        let want = exp[((file_offset + i) % PATTERN) as usize];
        if got != want {
            for b in 0..8u64 {
                let g = (got >> (8 * b)) & 0xff;
                let w = (file_offset + i + b) % PATTERN;
                if g != w {
                    eprintln!(
                        "VERIFY FAIL at file offset {}: want {w} got {g}",
                        file_offset + i + b
                    );
                    break;
                }
            }
            return false;
        }
        i += 8;
    }
    while i < len {
        let got = unsafe { *base.add(i as usize) };
        let want = pattern_byte(file_offset + i);
        if got != want {
            eprintln!("VERIFY FAIL at file offset {}: want {want} got {got}", file_offset + i);
            return false;
        }
        i += 1;
    }
    true
}

fn gbps(bytes: u64, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e9
}

fn geometry(chunk: u64, ring: u32, max_loads: u32) -> Geometry {
    Geometry {
        slot_bytes: chunk,
        slot_count: ring,
        max_loads_per_batch: max_loads,
        priority: Priority::Normal,
    }
}

/// The windowed io-only phase: submit a ring's worth, CPU-wait them all, then
/// verify. Only submit+wait is timed; verification runs outside the window so
/// the reported number is the IO, not the CPU byte-loop.
fn io_only(io: &mut Engine, region: &mut Regions, chunks: u64) -> (Duration, bool) {
    let base = region.alloc(chunks * CHUNK);
    let mut io_time = Duration::ZERO;
    let mut ok = true;
    let mut off: u64 = 0;
    while off < chunks {
        let mut leases: Vec<apxinf_io::Lease> = Vec::new();
        let mut views: Vec<(SlotView, u64)> = Vec::new();
        let t = Instant::now();
        for _ in 0..RING {
            if off >= chunks {
                break;
            }
            let lease = io.submit(&[Extent::new(base + off * CHUNK, 0, CHUNK)]).unwrap();
            views.push((io.slot_view(&lease), off));
            leases.push(lease);
            off += 1;
        }
        for lease in leases {
            lease.wait().unwrap();
        }
        io_time += t.elapsed();
        for (view, k) in views {
            if !verify(view.buffer(), base + k * CHUNK, CHUNK) {
                ok = false;
            }
        }
    }
    (io_time, ok)
}

// ---------------------------------------------------------------- compute

const BURN_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void burn(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                 constant uint &n [[buffer(2)]], constant uint &iters [[buffer(3)]],
                 uint gid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint it = 0; it < iters; ++it)
        for (uint i = gid; i < n; i += 1024u) acc += src[i] * (1.0f + float(it & 3u));
    dst[gid] = acc;
}
"#;

fn burn(cb: apxinf_io::GpuCmdBuf, pipe: &bench::Pipeline, src: MetalBuffer, dst: MetalBuffer) {
    let n = (CHUNK / 4) as u32;
    bench::dispatch(
        cb,
        pipe,
        &[src, dst],
        &[n, BURN_ITERS],
        [1024, 1, 1],
        [1024, 1, 1],
    );
}

const COPY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void copyk(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                  uint gid [[thread_position_in_grid]]) {
    dst[gid] = src[gid];
}
"#;

/// Seal a chunk's bytes into a private staging buffer, inside the consumer's
/// command buffer before it releases the slot, so verification can read the
/// chunk after the slot's next occupant has been allowed to overwrite it.
fn seal(cb: apxinf_io::GpuCmdBuf, pipe: &bench::Pipeline, src: MetalBuffer, dst: MetalBuffer) {
    bench::dispatch(cb, pipe, &[src, dst], &[], [CHUNK, 1, 1], [256, 1, 1]);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut path = DEFAULT_PATH.to_string();
    let mut prepare_only = false;
    let mut single_shot = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prepare" => prepare_only = true,
            "--single-shot" => single_shot = true,
            "--file" => {
                i += 1;
                path = args.get(i).expect("--file needs a path").clone();
            }
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }

    let ram = hw_memsize();
    let required = (ram * 3) / 2;

    if prepare_only {
        write_pattern(&path, required);
        return;
    }

    let meta = std::fs::metadata(&path).expect("benchmark file missing; run --prepare");
    let bytes = meta.len();
    let ratio = bytes as f64 / ram as f64;
    println!(
        "file {path} ({:.1} GiB, working set {ratio:.2}x RAM, required >= {:.2}x)",
        bytes as f64 / (1u64 << 30) as f64,
        required as f64 / ram as f64,
    );
    if bytes < required {
        eprintln!("REFUSING: working set {ratio:.2}x RAM < 1.5x; a small file is a cache benchmark wearing an IO benchmark's label");
        std::process::exit(1);
    }

    if single_shot {
        raw_single_shot(&path, region_start(bytes));
        return;
    }

    overlap_run(&path, region_start(bytes));
}

/// One run reads about this much, so the window must leave it room. The raw
/// control reads up to 8 GiB, the widest of the modes.
const RUN_BUDGET: u64 = 8 << 30;

/// Where this run's regions begin. A fixed start would let an earlier run's
/// cached bytes be the ones this run reads; a per-run window keeps a byte cold
/// even though the page cache cannot be dropped. Disjointness within the run is
/// still guaranteed by the monotonic allocator.
fn region_start(bytes: u64) -> u64 {
    let span = bytes.saturating_sub(RUN_BUDGET) >> 20;
    if span == 0 {
        return 0;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    (nanos % span) << 20
}

fn raw_single_shot(path: &str, region: u64) {
    let io = Engine::open(&PathBuf::from(path), geometry(CHUNK, 1, 1)).unwrap();
    let buf = bench::new_buffer(&io, CHUNK);
    // Raw MTLIO at 4 MiB and 16 KiB: the probe controls the engine is measured
    // against. One command buffer, one wait each.
    for (label, chunk, reps) in [("4 MiB", CHUNK, 64u64), ("16 KiB", SPARSE, 512u64)] {
        let total = chunk * reps;
        let t0 = Instant::now();
        let mut ok = true;
        for r in 0..reps {
            let off = region + (chunk * r) % (8 << 30);
            let secs = bench::raw_read(&io, &buf, 0, off, chunk);
            if secs < 0.0 {
                eprintln!("raw read failed");
                ok = false;
                break;
            }
            let first = unsafe { *bench::contents(MetalBuffer::from_raw(buf.raw())) };
            if first != pattern_byte(off) {
                eprintln!("raw VERIFY FAIL at {off}: want {} got {first}", pattern_byte(off));
                ok = false;
            }
        }
        let d = t0.elapsed();
        if ok {
            println!(
                "control  raw single-shot MTLIO at {label}: {:.2} GB/s over {} ({} reads)",
                gbps(total, d),
                fmt_bytes(total),
                reps
            );
        }
    }
}

// ---------------------------------------------------------------- overlap

struct Compute {
    pipe: bench::Pipeline,
    src: MetalBuffer,
    dst: MetalBuffer,
}

fn overlap_run(path: &str, start: u64) {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, RING, 1)).unwrap();
    let queue = bench::new_queue(&io);
    let pipe = bench::compile_msl(&io, BURN_MSL, "burn").expect("compile burn");
    let copy_pipe = bench::compile_msl(&io, COPY_MSL, "copyk").expect("compile copy");
    let work = bench::new_buffer(&io, CHUNK);
    let out = bench::new_buffer(&io, 4096);
    let compute = Compute {
        pipe,
        src: MetalBuffer::from_raw(work.raw()),
        dst: MetalBuffer::from_raw(out.raw()),
    };

    let mut invalid = false;
    let mut region = Regions::new(start);

    // Canary: a 64 MiB region read twice. The second pass must be much faster,
    // proving the page cache is active here and that reading a byte once is the
    // only way to keep it out of a number.
    let canary = region.alloc(CANARY_BYTES);
    let canary_first = time_region_io(&mut io, canary, CANARY_BYTES);
    let canary_second = time_region_io(&mut io, canary, CANARY_BYTES);
    let factor = canary_first.as_secs_f64() / canary_second.as_secs_f64();
    let canary_ok = factor >= 2.0;
    println!(
        "canary   re-read 64 MiB: {:.1} ms then {:.1} ms ({factor:.1}x) => page cache {}",
        ms(canary_first),
        ms(canary_second),
        if canary_ok { "ACTIVE, disjointness required" } else { "NOT active" }
    );
    if !canary_ok {
        invalid = true;
    }

    // io-only, three repetitions, minimum reported. Regions differ every rep.
    let mut io_runs: Vec<f64> = Vec::new();
    let mut io_ok = true;
    for _ in 0..3 {
        let (d, ok) = io_only(&mut io, &mut region, PHASE_CHUNKS);
        io_ok &= ok;
        io_runs.push(gbps(PHASE_CHUNKS * CHUNK, d));
    }
    let io_min = io_runs.iter().cloned().fold(f64::INFINITY, f64::min);
    let io_max = io_runs.iter().cloned().fold(0.0f64, f64::max);
    let io_spread = (io_max - io_min) / io_min * 100.0;
    let io_spread_ok = io_spread <= 10.0;
    let over_ceiling = io_max > CEILING_TRIPWIRE;

    // compute-only: the same dispatches with no IO.
    let t0 = Instant::now();
    for _ in 0..PHASE_CHUNKS {
        let cb = queue.command_buffer();
        burn(cb, &compute.pipe, compute.src, compute.dst);
        bench::commit(cb);
        bench::wait(cb);
    }
    let compute_only = t0.elapsed();
    let compute_ms_per_chunk = ms(compute_only) / PHASE_CHUNKS as f64;

    // serial: submit, CPU-wait, verify; then the burn over the loaded slot and
    // GPU-wait. Nothing overlaps.
    let serial_base = region.alloc(PHASE_CHUNKS * CHUNK);
    let mut serial_io = Duration::ZERO;
    let mut serial_compute = Duration::ZERO;
    let mut serial_ok = true;
    for k in 0..PHASE_CHUNKS {
        let ti = Instant::now();
        let lease = io.submit(&[Extent::new(serial_base + k * CHUNK, 0, CHUNK)]).unwrap();
        let view = io.slot_view(&lease);
        lease.wait().unwrap();
        serial_io += ti.elapsed();
        if !verify(view.buffer(), serial_base + k * CHUNK, CHUNK) {
            serial_ok = false;
            break;
        }
        let cb = queue.command_buffer();
        let tc = Instant::now();
        burn(cb, &compute.pipe, view.buffer(), compute.dst);
        bench::commit(cb);
        bench::wait(cb);
        serial_compute += tc.elapsed();
    }
    let serial = serial_io + serial_compute;

    // pipelined: every chunk's load is submitted without a CPU wait; the burn
    // command buffer waits on the load on device, reads the slot, seals it into
    // a private buffer, and releases the slot at its tail. Verification reads
    // the sealed copy, so it never races the next occupant's overwrite, and its
    // CPU time is subtracted from the wall, the same way io-only excludes it: it
    // is harness overhead, not IO and not the consumer's compute.
    let pipelined_base = region.alloc(PHASE_CHUNKS * CHUNK);
    let mut pipelined_ok = true;
    let staging: Vec<bench::Buffer> = (0..RING).map(|_| bench::new_buffer(&io, CHUNK)).collect();
    let mut pending: Vec<(apxinf_io::GpuCmdBuf, MetalBuffer, u64)> = Vec::new();
    let pipelined = {
        let t0 = Instant::now();
        let mut verify_time = Duration::ZERO;
        for k in 0..PHASE_CHUNKS {
            if pending.len() as u32 >= RING {
                let (cb, stg, off) = pending.remove(0);
                bench::wait(cb);
                let tv = Instant::now();
                if !verify(stg, pipelined_base + off * CHUNK, CHUNK) {
                    pipelined_ok = false;
                }
                verify_time += tv.elapsed();
            }
            let si = (k % RING as u64) as usize;
            let lease = io.submit(&[Extent::new(pipelined_base + k * CHUNK, 0, CHUNK)]).unwrap();
            let view = io.slot_view(&lease);
            let stg = MetalBuffer::from_raw(staging[si].raw());
            let cb = queue.command_buffer();
            lease.awaits().encode_wait(cb);
            burn(cb, &compute.pipe, view.buffer(), compute.dst);
            seal(cb, &copy_pipe, view.buffer(), stg);
            lease.recycle_on(cb).unwrap();
            bench::commit(cb);
            pending.push((cb, stg, k));
        }
        for (cb, stg, off) in pending {
            bench::wait(cb);
            let tv = Instant::now();
            if !verify(stg, pipelined_base + off * CHUNK, CHUNK) {
                pipelined_ok = false;
            }
            verify_time += tv.elapsed();
        }
        t0.elapsed().saturating_sub(verify_time)
    };

    // Report the four numbers together.
    println!(
        "overlap  io-only {:.2} GB/s (min of 3: {}) | compute {:.2} ms/chunk | serial {:.1} ms = io {:.1} + compute {:.1}",
        io_min,
        io_runs.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join("/"),
        compute_ms_per_chunk,
        ms(serial),
        ms(serial_io),
        ms(serial_compute),
    );
    let ratio = serial.as_secs_f64() / pipelined.as_secs_f64();
    let ideal = f64::max(io_min, gbps(PHASE_CHUNKS * CHUNK, compute_only));
    let pipelined_gbps = gbps(PHASE_CHUNKS * CHUNK, pipelined);
    println!(
        "         pipelined {:.1} ms ({pipelined_gbps:.2} GB/s effective, {ratio:.2}x)  verify={}  both modes",
        ms(pipelined),
        if serial_ok && pipelined_ok && io_ok { "ok" } else { "FAIL" },
    );

    if !(serial_ok && pipelined_ok && io_ok) {
        invalid = true;
    }
    if !io_spread_ok {
        eprintln!("io-only spread {io_spread:.1}% > 10%: the signature of partial caching; run discarded");
        invalid = true;
    }
    if over_ceiling {
        eprintln!("peak read {io_max:.2} GB/s > {CEILING_TRIPWIRE} GB/s: CACHE-CONTAMINATION SUSPECTED");
        invalid = true;
    }
    let overlap_real = ratio > 1.05 && pipelined_gbps <= CEILING_TRIPWIRE;
    println!(
        "honesty  io-only spread {io_spread:.1}% (< 10% ok={io_spread_ok}) | peak read {io_max:.2} <= {CEILING_TRIPWIRE} tripwire | overlap {:.2}x (ideal {:.2}) | verdict {}",
        ratio,
        ideal,
        if !invalid && overlap_real { "VALID: overlap is real" } else if invalid { "INVALID" } else { "NO OVERLAP" },
    );

    if invalid {
        std::process::exit(1);
    }
}

fn time_region_io(io: &mut Engine, base: u64, bytes: u64) -> Duration {
    // Timing helper for the canary only; the passes are meant to touch bytes
    // more than once, which every measuring phase avoids.
    let chunk = CHUNK.min(bytes);
    let reps = bytes / chunk;
    let t0 = Instant::now();
    for r in 0..reps {
        let lease = io
            .submit(&[Extent::new(base + r * chunk, 0, chunk)])
            .unwrap();
        lease.wait().unwrap();
    }
    t0.elapsed()
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
    } else {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    }
}
