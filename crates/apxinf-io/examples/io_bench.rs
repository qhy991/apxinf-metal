//! The benchmark-honesty harness and the end-to-end smoke test.
//!
//! The page cache cannot be dropped on this machine, so a number is only
//! trustworthy when a cached byte cannot enter it and contamination would be
//! visible if it did. This harness therefore refuses a file smaller than 1.5x
//! RAM, reads each region once, proves the page cache is active with a canary,
//! measures the run's own warm-destination reference and trips when any read
//! phase beats it by 1.25x, verifies content in every phase, reports the minimum
//! of repeated io-only runs, and prints the overlap numbers, a block-size sweep,
//! a scattered-page mode, an in-flight-depth report, and a raw single-shot
//! control.
//!
//!   io_bench --prepare               write the pattern file once and exit
//!   io_bench --mode all              every phase, one run (the full run)
//!   io_bench --mode overlap          the overlap phases and the honesty verdict
//!   io_bench --mode sweep            the block-size sweep
//!   io_bench --mode control          the raw single-shot MTLIO control
//!   io_bench --mode pages            random 16 KiB sampled without replacement
//!   io_bench --mode depth            throughput against slot_count
//!   io_bench --file <path>           override the default file
//!
//! Every number printed here comes from a run on this machine.

#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use apxinf_io::{bench, Engine, Extent, Geometry, MetalBuffer, SlotView};

const DEFAULT_PATH: &str = "/var/tmp/apxinf-io-bench.bin";
/// 4 MiB is where MTLIO reaches the device ceiling; 16 KiB is the sparse-page
/// case the engine must not regress.
const CHUNK: u64 = 4 << 20;
const SPARSE: u64 = 16 << 10;
const PATTERN: u64 = 251;
/// A read phase trips when its rate beats BOTH a ceiling and the margin over
/// the run's own warm-destination reference, whichever is larger.
///
/// The ceiling is the device's own rate, not a constant, because a constant
/// tuned to one device is blind on a slower one. The M2's internal SSD reads at
/// 3.13 GB/s cold, so an 8.0 GB/s constant sat just above its honest band and
/// caught its 9.37-13.6 GB/s cached reads. The same constant on the mini's T7
/// (988 MB/s over USB) sat eight times above the link: a phase that read cached
/// bytes at 3.90 GB/s, four times the device, did not trip. Now the ceiling is
/// this run's own cold-device probes times `DEVICE_READ_BAND`.
///
/// The margin alone is not enough, which is why a ceiling exists at all. A
/// single-slot reference measures per-load latency, and under load it drifted
/// from 1.66 to 6.63 GB/s across eight runs while `serial`, the phase it
/// bounds, measured 4.17 to 6.01 in the same twelve. The reference's spread is
/// wider than the margin, so a ratio on its own fires on noise.
const CONTAMINATION_MARGIN: f64 = 1.25;
/// The widest ratio an honest read reaches over the device's own cold read.
/// Destination cache state is what moves a read inside this band: on the M2 a
/// cold destination measures 3.13 GB/s and a warm one 6.2 to 6.63, so the
/// longest legitimate ratio there is 2.12. 2.5 clears that with room for a
/// device whose warm advantage is larger, and still sits below the 9.37 GB/s
/// page-cached band on the machine the old absolute ceiling was tuned to
/// (2.5 x 3.13 = 7.83, against that ceiling's 8.0).
const DEVICE_READ_BAND: f64 = 2.5;
/// The highest honest-read rate this harness will accept, whatever the device
/// probes say. It caps the device-relative ceiling in both directions. A cached
/// probe would otherwise raise the ceiling behind the phase it was meant to
/// judge, which is the one hole a purely relative tripwire cannot close: on the
/// M2 a cached 4 MiB sweep point reads 11 GB/s, and `min(8.0, 2.5 x 11)` still
/// trips it while `2.5 x 11` alone would not. It is also the ceiling for a mode
/// that measured no device probe at all. Being a constant it is wrong for a
/// device whose honest reads exceed it, so raising it is the first thing to
/// check if an honest phase ever trips at the top of this number.
const HONEST_READ_CEILING: f64 = 8.0;
/// The size of one cold sequential device probe, read once from a fresh region.
/// Two probes bracket a run, because a probe is a one-sided estimate: congestion
/// only depresses it, so the estimate is the max over probes and not any one of
/// them. A single probe taken first is not enough. On the M2, measured
/// 2026-12-07 immediately after `--prepare` wrote 1.5x RAM, the leading probe
/// read at 0.74 GB/s while the same run's later sweep read 2.52 GB/s cold, so a
/// tripwire scaled off the leading probe alone flagged four legitimate phases.
const PROBE_BYTES: u64 = 64 << 20;
/// Single-slot 4 MiB loads measure the warm-destination reference; the count
/// matches the 4 MiB control's reads so the two references compare directly.
const WARM_LOADS: u64 = 64;
const CANARY_BYTES: u64 = 64 << 20;
/// 1 GiB per io phase; the file holds far more, so phases never share a byte.
const PHASE_CHUNKS: u64 = 256;
const RING: u32 = 4;
/// Tuned so one burn dispatch costs about what one 4 MiB load costs, which is
/// what makes overlap measurable rather than one side dominating.
const BURN_ITERS: u32 = 8;
/// Leading bytes verified per chunk in the sweep, pages, and depth phases; the
/// full block is verified where the phases are few enough to afford it.
const PREFIX: u64 = 4 << 10;
const GIB: u64 = 1 << 30;

/// The block-size sweep: the sizes the MTLIO block-size curve names.
const SWEEP_SIZES: [u64; 5] = [16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20];
/// Bytes read at each sweep size; large enough to show the knee, small enough
/// that 16 KiB (message-rate-bound) does not dominate the run.
const SWEEP_BYTES: u64 = 256 << 20;

/// Scattered pages: three iterations, each sampling a fresh pool without
/// replacement, reporting the per-iteration rate and its median.
const PAGES_ITERS: usize = 3;
const PAGES_POOL_PAGES: u64 = 4096; // 64 MiB pool per iteration
const PAGES_COUNT: usize = 1024; // 16 MiB sampled per iteration

/// In-flight depth: hold up to `slot_count` 16 KiB loads before waiting, and
/// report where throughput stops rising. The block is latency-bound, the regime
/// where a serializing queue shows up; a 4 MiB block is bandwidth-bound and no
/// depth can help it.
const DEPTHS: [u32; 4] = [1, 2, 4, 8];
const DEPTH_BYTES: u64 = 128 << 20;

/// Each mode owns a fixed slice of the file, so a run that executes several
/// phases keeps the disjointness discipline the honesty rules require.
const OFF_SWEEP: u64 = 0;
const OFF_OVERLAP: u64 = 2 * GIB;
const OFF_CONTROL: u64 = 8 * GIB;
const OFF_PAGES: u64 = 9 * GIB;
const OFF_DEPTH: u64 = 10 * GIB;
const OFF_WARM: u64 = 11 * GIB;
/// The closing device probe's region, above the warm reference's 256 MiB and
/// still inside the budget.
const OFF_PROBE: u64 = 11 * GIB + 512 * (1 << 20);
/// The span the layout above occupies; a run's start must leave this much file.
const REGION_BUDGET: u64 = 12 * GIB;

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
        if written.is_multiple_of(4 << 30) {
            eprintln!("prepared {:.1} GiB", written as f64 / GIB as f64);
        }
    }
    w.flush().expect("flush");
    eprintln!("prepared {path}: {:.1} GiB", bytes as f64 / GIB as f64);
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
                    eprintln!("VERIFY FAIL at file offset {}: want {w} got {g}", file_offset + i + b);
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

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// A phase's rate as a multiple of the run's warm-destination reference, so a
/// reader can see how close it came to the contamination tripwire (1.25x).
fn ratio_to(g: f64, reference: f64) -> String {
    if reference > 0.0 {
        format!("{:.2}x", g / reference)
    } else {
        "n/a".to_string()
    }
}

fn fmt_bytes(b: u64) -> String {
    if b >= GIB {
        format!("{:.1} GiB", b as f64 / GIB as f64)
    } else {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    }
}

fn fmt_block(b: u64) -> String {
    if b >= 1 << 20 {
        format!("{} MiB", b >> 20)
    } else {
        format!("{} KiB", b >> 10)
    }
}

fn geometry(chunk: u64, ring: u32, max_loads: u32) -> Geometry {
    Geometry {
        slot_bytes: chunk,
        slot_count: ring,
        max_loads_per_batch: max_loads,
    }
}

fn nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

/// Where this run's regions begin. A fixed start would let an earlier run's
/// cached bytes be the ones this run reads; a per-run window keeps a byte cold
/// even though the page cache cannot be dropped. Disjointness within the run is
/// still guaranteed by the monotonic allocators and the fixed mode offsets.
/// The start is drawn from `nanos`, so two runs land anywhere in the span and
/// can collide; the collision probability is printed in the honesty line.
fn region_start(bytes: u64) -> u64 {
    let span = bytes.saturating_sub(REGION_BUDGET) >> 20;
    if span == 0 {
        return 0;
    }
    (nanos() % span) << 20
}

/// Which read regime a phase's destination is in. A cold destination has never
/// been read; a warm one was read in full just before the load lands. The two
/// run at different rates on the same device, so the contamination tripwire
/// compares a phase to the run's own warm-destination reference.
#[derive(Clone, Copy)]
enum Regime {
    Cold,
    Warm,
}

impl Regime {
    fn label(self) -> &'static str {
        match self {
            Regime::Cold => "cold",
            Regime::Warm => "warm",
        }
    }
}

/// The peak of every read phase, whether any of them failed content, and every
/// read-bearing rate with the phase it came from. `rates` exists so a
/// contaminated phase names itself in the verdict instead of silently dropping
/// out of the run, and so the tripwire sees every read phase, not only the
/// ones that feed `peak` through `note_peak`.
struct Honesty {
    peak: f64,
    invalid: bool,
    /// Every phase that failed content, by name, so an INVALID verdict says
    /// what failed instead of only that something did.
    failures: Vec<&'static str>,
    /// The run's warm-destination read rate, set by `warm_run` before any phase.
    warm_ref: f64,
    /// Every cold sequential device probe this run took, in GB/s: the canary's
    /// first pass and the closing probe. `device_ref` is their max, because
    /// congestion only depresses a probe, so the fastest one is the best
    /// estimate of what the device can serve. Empty when no probe ran, which
    /// `limit_basis` reports as the absolute ceiling rather than reading as a
    /// device that serves zero.
    device_probes: Vec<f64>,
    rates: Vec<(String, f64, Regime)>,
}

impl Honesty {
    fn note_peak(&mut self, g: f64) {
        if g > self.peak {
            self.peak = g;
        }
    }
    /// Record one read-bearing rate under its phase's name and regime, and fold
    /// it into the tripwire peak. Every phase that measures reads calls this; a
    /// phase whose number blends reads with compute or CPU verification must say
    /// so in a comment instead of inventing a feed.
    fn note_rate(&mut self, phase: &str, g: f64, regime: Regime) {
        self.note_peak(g);
        self.rates.push((phase.to_string(), g, regime));
    }
    fn set_warm_ref(&mut self, g: f64) {
        self.warm_ref = g;
    }
    fn note_device_probe(&mut self, g: f64) {
        self.device_probes.push(g);
    }
    /// The device's demonstrated cold read rate, or zero when no probe ran.
    fn device_ref(&self) -> f64 {
        self.device_probes.iter().copied().fold(0.0, f64::max)
    }
    /// The contamination tripwire: a read above this is faster than an honest
    /// destination on this device can serve, so it measured cached bytes. The
    /// ceiling is the device's own probe rate times the honest band, capped at
    /// `HONEST_READ_CEILING` so a cached probe cannot raise the ceiling behind
    /// the phase it judges, and the cap is the whole ceiling in a run that took
    /// no probe. A device at 988 MB/s gets a tripwire near 2.5 GB/s instead of
    /// one at 8.0 that it can never reach.
    fn ceiling(&self) -> f64 {
        let device = self.device_ref();
        if device > 0.0 {
            HONEST_READ_CEILING.min(device * DEVICE_READ_BAND)
        } else {
            HONEST_READ_CEILING
        }
    }
    fn limit(&self) -> f64 {
        self.ceiling().max(self.warm_ref * CONTAMINATION_MARGIN)
    }
    /// Which term set the tripwire, so the printed line says what the number
    /// means and whether a device measured it at all.
    fn limit_basis(&self) -> String {
        if self.device_ref() <= 0.0 {
            format!(
                "{HONEST_READ_CEILING:.1} GB/s, no device probe ran in this mode to scale it"
            )
        } else if self.warm_ref * CONTAMINATION_MARGIN > self.ceiling() {
            format!("{CONTAMINATION_MARGIN}x the run's warm-destination reference")
        } else {
            format!(
                "{DEVICE_READ_BAND}x the device's own {:.2} GB/s cold probe, capped at {HONEST_READ_CEILING:.1}",
                self.device_ref()
            )
        }
    }
    fn fail(&mut self, where_: &'static str) {
        self.invalid = true;
        if !self.failures.contains(&where_) {
            self.failures.push(where_);
        }
    }
}

// ---------------------------------------------------------------- io phases

/// The rolling io-only phase: RING leases in flight continuously, the same fed
/// discipline as the pipelined loop minus the compute and the release encode,
/// so its rate is comparable to the pipelined phase's. Each retired chunk's
/// bytes are copied to a private buffer before its refill is submitted, so the
/// refill may reuse the slot and the copy can still be verified after the last
/// load has been submitted; the timed window is then submit+wait plus the
/// copies, with no pattern-check byte-loop inside it. CPU verification is
/// never subtracted from an IO window in this harness: while the CPU reads a
/// shared-storage slot, coalesced MTLIO writes to the other in-flight slots
/// do not retire, so subtracted time is not IO-free and the subtracted rate
/// lands far above the device ceiling.
fn io_only(io: &mut Engine, region: &mut Regions, chunks: u64) -> (Duration, bool) {
    let base = region.alloc(chunks * CHUNK);
    let mut ok = true;
    let mut pending: VecDeque<(apxinf_io::Lease, u64)> = VecDeque::new();
    let mut copies: VecDeque<(Vec<u8>, u64)> = VecDeque::new();
    let t0 = Instant::now();
    for k in 0..chunks {
        if pending.len() as u32 >= RING {
            let (lease, off) = pending.pop_front().unwrap();
            let view = io.slot_view(&lease);
            lease.wait().unwrap();
            let src = bench::contents(view.buffer());
            let mut copy = vec![0u8; CHUNK as usize];
            unsafe { std::ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), CHUNK as usize) };
            copies.push_back((copy, off));
        }
        let lease = io.submit(&[Extent::new(base + k * CHUNK, 0, CHUNK)]).unwrap();
        pending.push_back((lease, k));
    }
    for (lease, off) in pending {
        let view = io.slot_view(&lease);
        lease.wait().unwrap();
        let src = bench::contents(view.buffer());
        let mut copy = vec![0u8; CHUNK as usize];
        unsafe { std::ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), CHUNK as usize) };
        copies.push_back((copy, off));
    }
    let io_time = t0.elapsed();
    for (copy, off) in copies {
        let exp = exp_table();
        let words = copy.as_ptr() as *const u64;
        let mut good = true;
        let mut i: u64 = 0;
        while i + 8 <= CHUNK {
            let got = unsafe { *words.add((i / 8) as usize) };
            if got != exp[((base + off * CHUNK + i) % PATTERN) as usize] {
                good = false;
                break;
            }
            i += 8;
        }
        if !good {
            ok = false;
        }
    }
    (io_time, ok)
}

/// A 64 MiB region read twice. The second pass must be much faster, proving the
/// page cache is active here and that reading a byte once is the only way to
/// keep it out of a number.
///
/// The first pass is also the run's leading cold-device probe, so it feeds the
/// ceiling every other phase is judged against. The premise test is what makes
/// that safe: a first pass served from cache cannot be twice as slow as the
/// second, so a cached probe fails the canary instead of raising the ceiling.
/// It is only half the estimate though, since it is taken at the run's most
/// congested moment; `device_probe` takes the other half at the end.
fn canary_phase(io: &mut Engine, region: &mut Regions, h: &mut Honesty) -> bool {
    let canary = region.alloc(CANARY_BYTES);
    let first = time_region_io(io, canary, CANARY_BYTES);
    let second = time_region_io(io, canary, CANARY_BYTES);
    let factor = first.as_secs_f64() / second.as_secs_f64();
    let ok = factor >= 2.0;
    let device = gbps(CANARY_BYTES, first);
    h.note_device_probe(device);
    println!(
        "canary   re-read 64 MiB: {:.1} ms then {:.1} ms ({factor:.1}x) => {}; first pass {device:.2} GB/s is the leading cold-device probe",
        ms(first),
        ms(second),
        if ok {
            "page cache ACTIVE, disjointness required"
        } else {
            "page cache premise NOT demonstrated: these 64 MiB were already cached before the first pass, or are not retained at this size under this load, so this run is not a fresh-bytes measurement"
        }
    );
    ok
}

/// The block-size sweep. Each size reads its own region; only submit+wait is
/// timed, and the leading bytes of each chunk are content-checked outside the
/// window, so the rate is the IO and never the verifier.
fn sweep_phase(io: &mut Engine, region: &mut Regions, block: u64) -> (f64, bool) {
    let base = region.alloc(SWEEP_BYTES);
    let reps = SWEEP_BYTES / block;
    let mut io_time = Duration::ZERO;
    let mut ok = true;
    let mut r: u64 = 0;
    while r < reps {
        let mut leases: Vec<apxinf_io::Lease> = Vec::new();
        let mut views: Vec<(SlotView, u64)> = Vec::new();
        let t = Instant::now();
        for _ in 0..RING {
            if r >= reps {
                break;
            }
            let lease = io.submit(&[Extent::new(base + r * block, 0, block)]).unwrap();
            views.push((io.slot_view(&lease), r));
            leases.push(lease);
            r += 1;
        }
        for lease in leases {
            lease.wait().unwrap();
        }
        io_time += t.elapsed();
        for (view, k) in views {
            if !verify(view.buffer(), base + k * block, PREFIX.min(block)) {
                ok = false;
            }
        }
    }
    (gbps(SWEEP_BYTES, io_time), ok)
}

fn sweep_run(path: &str, base: u64, h: &mut Honesty) {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, RING, 1)).unwrap();
    let mut region = Regions::new(base);
    let mut parts = Vec::new();
    let mut ok = true;
    for &block in &SWEEP_SIZES {
        let (g, good) = sweep_phase(&mut io, &mut region, block);
        h.note_rate("sweep", g, Regime::Cold);
        ok &= good;
        parts.push(format!(
            "{} {:.2} ({})",
            fmt_block(block),
            g,
            ratio_to(g, h.warm_ref)
        ));
    }
    println!(
        "sweep    {} {} GB/s",
        Regime::Cold.label(),
        parts.join(" | ")
    );
    if !ok {
        h.fail("sweep content");
    }
}

/// Fisher-Yates over the page indices with a per-iteration seed, so the sample
/// is random and takes each page at most once.
fn shuffle(v: &mut [u32], seed: u64) {
    let mut s = seed | 1;
    for i in (1..v.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

fn pages_run(path: &str, base: u64, h: &mut Honesty) {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, RING, 1)).unwrap();
    let mut region = Regions::new(base);
    let nonce = nanos();
    let mut rates = Vec::new();
    let mut ok = true;
    for it in 0..PAGES_ITERS {
        let pool = region.alloc(PAGES_POOL_PAGES * SPARSE);
        let mut idx: Vec<u32> = (0..PAGES_POOL_PAGES as u32).collect();
        shuffle(&mut idx, nonce ^ (it as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let pick = &idx[..PAGES_COUNT];
        let mut io_time = Duration::ZERO;
        for &p in pick {
            let off = pool + p as u64 * SPARSE;
            let t = Instant::now();
            let lease = io.submit(&[Extent::new(off, 0, SPARSE)]).unwrap();
            let view = io.slot_view(&lease);
            lease.wait().unwrap();
            io_time += t.elapsed();
            // Verified before the next submit, so the slot still holds this page.
            if !verify(view.buffer(), off, PREFIX.min(SPARSE)) {
                ok = false;
            }
        }
        rates.push(gbps(PAGES_COUNT as u64 * SPARSE, io_time));
    }
    let mut sorted = rates.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    h.note_rate(
        "pages",
        rates.iter().cloned().fold(0.0f64, f64::max),
        Regime::Cold,
    );
    println!(
        "pages    {} random 16 KiB, sampled without replacement, fresh region per iteration, one page in flight at a time (per-read latency, not a ceiling): {} (median {median:.2})",
        Regime::Cold.label(),
        rates
            .iter()
            .map(|r| format!("{r:.2} ({})", ratio_to(*r, h.warm_ref)))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if !ok {
        h.fail("pages content");
    }
}

/// Throughput against `slot_count`. A depth-8 ring that behaves like depth-2
/// means the queue serialized, which is the open question the sweep must answer.
fn depth_run(path: &str, base: u64, h: &mut Honesty) {
    let mut region = Regions::new(base);
    let mut rows: Vec<(u32, f64)> = Vec::new();
    for &d in &DEPTHS {
        let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, d, 1)).unwrap();
        let base_d = region.alloc(DEPTH_BYTES);
        let reps = DEPTH_BYTES / SPARSE;
        let mut io_time = Duration::ZERO;
        let mut ok = true;
        let mut r: u64 = 0;
        while r < reps {
            let mut leases: Vec<apxinf_io::Lease> = Vec::new();
            let mut views: Vec<(SlotView, u64)> = Vec::new();
            let t = Instant::now();
            for _ in 0..d {
                if r >= reps {
                    break;
                }
                let lease = io.submit(&[Extent::new(base_d + r * SPARSE, 0, SPARSE)]).unwrap();
                views.push((io.slot_view(&lease), r));
                leases.push(lease);
                r += 1;
            }
            for lease in leases {
                lease.wait().unwrap();
            }
            io_time += t.elapsed();
            for (view, k) in views {
                if !verify(view.buffer(), base_d + k * SPARSE, PREFIX.min(SPARSE)) {
                    ok = false;
                }
            }
        }
        let g = gbps(DEPTH_BYTES, io_time);
        h.note_rate("depth", g, Regime::Cold);
        if !ok {
            h.fail("depth content");
        }
        rows.push((d, g));
    }
    let max = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    let knee = rows
        .iter()
        .find(|r| r.1 >= max * 0.95)
        .map(|r| r.0)
        .unwrap_or(rows[0].0);
    println!(
        "depth    {} slot_count {}  GB/s => saturated at depth {knee}",
        Regime::Cold.label(),
        rows.iter()
            .map(|(d, g)| format!("{d}: {g:.2} ({})", ratio_to(*g, h.warm_ref)))
            .collect::<Vec<_>>()
            .join(" | ")
    );
}

/// One bare MTLIO command buffer and one wait each, bypassing the ring: the
/// control beside the engine.
fn control_run(path: &str, base: u64, h: &mut Honesty) {
    let io = Engine::open(&PathBuf::from(path), geometry(CHUNK, 1, 1)).unwrap();
    let buf = bench::new_buffer(&io, CHUNK);
    let mut region = Regions::new(base);
    for (label, chunk, reps) in [("4 MiB", CHUNK, 64u64), ("16 KiB", SPARSE, 512u64)] {
        let rbase = region.alloc(chunk * reps);
        let total = chunk * reps;
        let t0 = Instant::now();
        let mut ok = true;
        for r in 0..reps {
            let off = rbase + chunk * r;
            if bench::raw_read(&io, &buf, 0, off, chunk) < 0.0 {
                eprintln!("raw read failed");
                ok = false;
                break;
            }
            if !verify(buf.metal_buffer(), off, PREFIX.min(chunk)) {
                ok = false;
            }
        }
        let d = t0.elapsed();
        if ok {
            let g = gbps(total, d);
            h.note_rate("control", g, Regime::Cold);
            println!(
                "control  {} raw single-shot MTLIO at {label}: {g:.2} GB/s ({}) over {} ({} reads)",
                Regime::Cold.label(),
                ratio_to(g, h.warm_ref),
                fmt_bytes(total),
                reps
            );
        } else {
            h.fail("control read or its content");
        }
    }
}

/// The run's warm-destination reference: a single-slot engine reuses one
/// destination, and after each load that destination is read in full, so the
/// next load lands in a warm buffer. The scan both warms the destination and
/// checks its content; it is the warming action, not the work measured, so the
/// rate is the total bytes over the sum of the per-load waits.
fn warm_run(path: &str, base: u64, h: &mut Honesty) {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, 1, 1)).unwrap();
    let mut region = Regions::new(base);
    let rbase = region.alloc(WARM_LOADS * CHUNK);
    let mut wait_total = Duration::ZERO;
    let mut ok = true;
    for k in 0..WARM_LOADS {
        let off = rbase + k * CHUNK;
        let t = Instant::now();
        let lease = io.submit(&[Extent::new(off, 0, CHUNK)]).unwrap();
        let view = io.slot_view(&lease);
        lease.wait().unwrap();
        wait_total += t.elapsed();
        if !verify(view.buffer(), off, CHUNK) {
            ok = false;
        }
    }
    let g = gbps(WARM_LOADS * CHUNK, wait_total);
    h.set_warm_ref(g);
    h.note_rate("warm ref", g, Regime::Warm);
    if !ok {
        h.fail("warm-reference content");
    }
    println!(
        "warm-ref {}  single-slot 4 MiB loads, destination read in full after each: {g:.2} GB/s ({}) over {} ({} loads)",
        Regime::Warm.label(),
        ratio_to(g, g),
        fmt_bytes(WARM_LOADS * CHUNK),
        WARM_LOADS,
    );
}

// ---------------------------------------------------------------- overlap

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
    bench::dispatch(cb, pipe, &[src, dst], &[n, BURN_ITERS], [1024, 1, 1], [1024, 1, 1]);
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

struct Overlap {
    io_max: f64,
    spread: f64,
    /// The serial phase's io half expressed as a read rate over the phase's
    /// 1 GiB, so the tripwire can see a phase the output line only reports in
    /// milliseconds. Pure submit+wait per chunk, nothing else inside the
    /// window, so it is attributable to reads alone.
    serial_gbps: f64,
    /// Wall-time effective rate of the pipelined phase. This is a blend: the
    /// wall covers loads, the burn+seal compute, and the in-wall CPU prefix
    /// verify, so it is reported but does not feed the tripwire.
    pipelined_gbps: f64,
    ratio: f64,
    ideal: f64,
    /// Every byte-level check in the phase passed. This is the content failure
    /// the verdict names as `overlap content`.
    content_ok: bool,
    /// The two-sided identity `pipelined ~= max(io_only, sum(compute))` landed
    /// inside its band. It is a separate failure from content because it is a
    /// different defect with a different remedy, and reporting it as `overlap
    /// content` hid that: a run whose bytes were all correct was told its
    /// content failed when what missed was the identity.
    identity_ok: bool,
    verify_ok: bool,
}

/// The four overlap numbers, all at the same submission depth of RING so the
/// identity `pipelined ~= max(io_only, sum(compute))` is a real overlap ratio
/// and not a depth artifact. io-only is the min of three depth-RING runs;
/// compute-only keeps RING dispatches in flight; serial alternates one load
/// and one compute with nothing in flight; pipelined submits the next load
/// while the previous chunk's compute runs. Every compute-bearing phase does
/// the identical per-chunk work (burn + seal), so the only difference between
/// serial and pipelined is overlap. CPU verification is never subtracted from
/// an IO window in this harness: while the CPU reads a shared-storage slot,
/// the coalesced MTLIO writes to the other in-flight slots do not retire, so
/// the subtracted time is not IO-free.
fn overlap_phases(io: &mut Engine, region: &mut Regions, warm_ref: f64) -> Overlap {
    let queue = bench::new_queue(io);
    let pipe = bench::compile_msl(io, BURN_MSL, "burn").expect("compile burn");
    let copy_pipe = bench::compile_msl(io, COPY_MSL, "copyk").expect("compile copy");
    let work = bench::new_buffer(io, CHUNK);
    let out = bench::new_buffer(io, 4096);
    let src = work.metal_buffer();
    let dst = out.metal_buffer();

    let mut io_runs: Vec<f64> = Vec::new();
    let mut io_ok = true;
    for _ in 0..3 {
        let (d, ok) = io_only(io, region, PHASE_CHUNKS);
        io_ok &= ok;
        io_runs.push(gbps(PHASE_CHUNKS * CHUNK, d));
    }
    let io_min = io_runs.iter().cloned().fold(f64::INFINITY, f64::min);
    let io_max = io_runs.iter().cloned().fold(0.0f64, f64::max);
    let spread = (io_max - io_min) / io_min * 100.0;

    // compute-only: the same burn+seal dispatches as the pipelined phase, with
    // RING in flight and no IO, so its depth matches the pipelined phase.
    let staging: Vec<bench::Buffer> = (0..RING).map(|_| bench::new_buffer(io, CHUNK)).collect();
    let compute_only = {
        let t0 = Instant::now();
        let mut pending: Vec<apxinf_io::GpuCmdBuf> = Vec::new();
        for k in 0..PHASE_CHUNKS {
            if pending.len() as u32 >= RING {
                let cb = pending.remove(0);
                bench::wait(cb);
            }
            let si = (k % RING as u64) as usize;
            let stg = staging[si].metal_buffer();
            let cb = queue.command_buffer();
            burn(cb, &pipe, src, dst);
            seal(cb, &copy_pipe, src, stg);
            bench::commit(cb);
            pending.push(cb);
        }
        for cb in pending {
            bench::wait(cb);
        }
        t0.elapsed()
    };

    // serial: one load and one burn+seal at a time, nothing in flight, so its
    // io and compute halves simply add.
    let serial_base = region.alloc(PHASE_CHUNKS * CHUNK);
    let mut serial_io = Duration::ZERO;
    let mut serial_compute = Duration::ZERO;
    let mut serial_ok = true;
    let mut verify_time = Duration::ZERO;
    for k in 0..PHASE_CHUNKS {
        let ti = Instant::now();
        let lease = io.submit(&[Extent::new(serial_base + k * CHUNK, 0, CHUNK)]).unwrap();
        let view = io.slot_view(&lease);
        lease.wait().unwrap();
        serial_io += ti.elapsed();
        let cb = queue.command_buffer();
        let tc = Instant::now();
        burn(cb, &pipe, view.buffer(), dst);
        seal(cb, &copy_pipe, view.buffer(), staging[0].metal_buffer());
        bench::commit(cb);
        bench::wait(cb);
        serial_compute += tc.elapsed();
        let tv = Instant::now();
        if !verify(staging[0].metal_buffer(), serial_base + k * CHUNK, CHUNK) {
            serial_ok = false;
            break;
        }
        verify_time += tv.elapsed();
    }
    let serial = serial_io + serial_compute;

    // pipelined: every chunk's load is submitted without a CPU wait; the burn
    // command buffer waits on the load on device, reads the slot, seals it into
    // a private staging buffer, and releases the slot at its tail. Each chunk
    // seals into its own staging buffer, so the refill may commit before the
    // previous chunk's sealed copy is verified: no staging buffer is reused
    // until its verifier has run. The CPU verification stays inside the wall,
    // the same accounting io-only uses; subtracting it is unsound because the
    // pending command buffers share the device with the CPU's verification
    // reads, so the "excluded" time is not IO-free.
    let pipelined_base = region.alloc(PHASE_CHUNKS * CHUNK);
    let mut pipelined_ok = true;
    let own_staging: Vec<bench::Buffer> = (0..RING).map(|_| bench::new_buffer(io, CHUNK)).collect();
    let mut pending: Vec<(apxinf_io::GpuCmdBuf, MetalBuffer, u64)> = Vec::new();
    let pipelined = {
        let t0 = Instant::now();
        for k in 0..PHASE_CHUNKS {
            let mut deferred: Option<(MetalBuffer, u64)> = None;
            if pending.len() as u32 >= RING {
                let (cb, stg, off) = pending.remove(0);
                bench::wait(cb);
                deferred = Some((stg, off));
            }
            let lease = io.submit(&[Extent::new(pipelined_base + k * CHUNK, 0, CHUNK)]).unwrap();
            let view = io.slot_view(&lease);
            let stg = own_staging[(k % RING as u64) as usize].metal_buffer();
            let cb = queue.command_buffer();
            lease.awaits().encode_wait(cb);
            burn(cb, &pipe, view.buffer(), dst);
            seal(cb, &copy_pipe, view.buffer(), stg);
            lease.recycle_on(cb).unwrap();
            bench::commit(cb);
            pending.push((cb, stg, k));
            if let Some((vstg, voff)) = deferred {
                // The leading 4 KiB is the honesty rule's content check; a
                // full-chunk CPU verify inside the wall costs the run ~25% by
                // contending with the in-flight burn for the memory fabric.
                if !verify(vstg, pipelined_base + voff * CHUNK, PREFIX) {
                    pipelined_ok = false;
                }
            }
        }
        for (cb, stg, off) in pending {
            bench::wait(cb);
            if !verify(stg, pipelined_base + off * CHUNK, PREFIX) {
                pipelined_ok = false;
            }
        }
        t0.elapsed()
    };
    let ratio = serial.as_secs_f64() / pipelined.as_secs_f64();
    let pipelined_gbps = gbps(PHASE_CHUNKS * CHUNK, pipelined);
    let serial_gbps = gbps(PHASE_CHUNKS * CHUNK, serial_io);

    // The identity this harness exists to check: with no overlap the pipelined
    // phase pays io+compute; with full overlap it pays the larger of the two.
    // All times are at the same submission depth RING.
    let io_time_s = (PHASE_CHUNKS * CHUNK) as f64 / io_min / 1e9;
    let compute_time_s = compute_only.as_secs_f64();
    let ideal_time_s = f64::max(io_time_s, compute_time_s);
    let pipelined_time_s = pipelined.as_secs_f64();
    // The identity is two-sided. Perfect overlap cannot reach max(io,
    // compute): each chunk's burn waits on its own load's completion latency
    // before it starts, a per-chunk dependency ramp of ~0.4 ms (measured on
    // this machine as the dependent-chain excess over the compute-only loop)
    // that the bare max does not price in. The upper bound adds 40% for that
    // ramp and the phase's run-to-run spread; the lower bound subtracts 15%,
    // and a miss below it means the phase did less work than its parts
    // describe, which an upper bound alone cannot see. Overlap is absent only
    // when the upper bound is beaten from above.
    let upper = ideal_time_s * 1.40;
    let lower = ideal_time_s * 0.85;
    let overlap_ok = pipelined_time_s >= lower && pipelined_time_s <= upper;
    let miss_side = if pipelined_time_s > upper {
        "above the band: overlap absent"
    } else {
        "below the band: pipelined beat the max of its own parts, so a control is mismeasured"
    };
    let ideal = ideal_time_s;

    println!(
        "overlap  io_only {} {io_min:.2} GB/s ({} of warm-ref, max of 3: {}) | compute {:.2} ms/chunk | serial {} {:.1} ms = io {:.1} ({serial_gbps:.2} GB/s, {}) + compute {:.1}",
        Regime::Warm.label(),
        ratio_to(io_max, warm_ref),
        io_runs.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join("/"),
        ms(compute_only) / PHASE_CHUNKS as f64,
        Regime::Warm.label(),
        ms(serial),
        ms(serial_io),
        ratio_to(serial_gbps, warm_ref),
        ms(serial_compute),
    );
    println!(
        "         pipelined {} {:.1} ms ({pipelined_gbps:.2} GB/s effective, {} of warm-ref, {ratio:.2}x serial/pipelined)  verify={}  verification inside every wall (exclusion proved unsound)",
        Regime::Warm.label(),
        ms(pipelined),
        ratio_to(pipelined_gbps, warm_ref),
        if serial_ok && pipelined_ok && io_ok { "ok" } else { "FAIL" },
    );
    // serial runs one chunk at a time while the other phases run at RING, so
    // serial/pipelined mixes a depth effect with the overlap effect; the
    // identity below, all phases at RING, is the actual test of overlap.
    println!(
        "         identity pipelined {:.1} ms vs max(io {:.1}, compute {:.1}) ms, band [0.85x, 1.40x] of ideal: {} ({})",
        ms(pipelined),
        io_time_s * 1e3,
        compute_time_s * 1e3,
        if overlap_ok { "PASS" } else { "FAIL" },
        if overlap_ok {
            format!("overlap real; the serial/pipelined ratio {:.2}x is depth plus overlap, not an overlap factor", ratio)
        } else {
            miss_side.to_string()
        },
    );

    Overlap {
        io_max,
        spread,
        serial_gbps,
        pipelined_gbps,
        ratio,
        ideal,
        content_ok: serial_ok && pipelined_ok && io_ok,
        identity_ok: overlap_ok,
        verify_ok: serial_ok && pipelined_ok && io_ok && overlap_ok,
    }
}

/// The standalone overlap mode: the canary, then the four numbers.
fn overlap_run(path: &str, base: u64, h: &mut Honesty) -> Overlap {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, RING, 1)).unwrap();
    let mut region = Regions::new(base);
    if !canary_phase(&mut io, &mut region, h) {
        h.fail("the page-cache canary premise");
    }
    let o = overlap_phases(&mut io, &mut region, h.warm_ref);
    note_overlap_rates(h, &o);
    o
}

/// The closing cold-device probe: a fresh 64 MiB region read once, after every
/// phase, when the run is quiet. A probe can only understate the device, so the
/// ceiling is the max of the probes and a congested leading probe cannot by
/// itself tighten the tripwire under the phases that follow it.
fn device_probe(path: &str, base: u64, h: &mut Honesty) {
    let mut io = Engine::open(&PathBuf::from(path), geometry(CHUNK, 1, 1)).unwrap();
    let mut region = Regions::new(base);
    let fresh = region.alloc(PROBE_BYTES);
    let g = gbps(PROBE_BYTES, time_region_io(&mut io, fresh, PROBE_BYTES));
    h.note_device_probe(g);
    println!(
        "probe    cold {:.2} GB/s over {} after every phase is the closing device probe",
        g,
        fmt_bytes(PROBE_BYTES)
    );
}

/// Feed the tripwire every read-bearing rate the overlap phase produces. The
/// io-only max and the serial phase's io half are pure reads; the pipelined
/// phase's wall rate is a blend of reads, compute, and the in-wall CPU verify,
/// so per its own comment in `Overlap` it is reported but not fed. A
/// contaminated phase still prints its number on the overlap line and appears
/// in the verdict by name; nothing is dropped silently.
fn note_overlap_rates(h: &mut Honesty, o: &Overlap) {
    h.note_rate("io_only", o.io_max, Regime::Warm);
    h.note_rate("serial", o.serial_gbps, Regime::Warm);
    if !o.content_ok {
        h.fail("overlap content");
    }
    if !o.identity_ok {
        h.fail("the overlap identity band");
    }
}

/// This run's phase layout: name, offset from the run start, and length, all in
/// bytes. One list feeds both the footprint and the region-reuse probability,
/// so the two cannot disagree about the geometry.
fn phase_layout(mode: &str) -> Vec<(&'static str, u64, u64)> {
    let mut v = vec![
        ("warm ref", OFF_WARM, WARM_LOADS * CHUNK),
        ("probe", OFF_PROBE, PROBE_BYTES),
    ];
    let mut add = |on: bool, name: &'static str, off: u64, len: u64| {
        if on {
            v.push((name, off, len));
        }
    };
    add(
        mode == "all" || mode == "sweep",
        "sweep",
        OFF_SWEEP,
        SWEEP_SIZES.len() as u64 * SWEEP_BYTES,
    );
    add(
        mode == "all" || mode == "overlap",
        "overlap",
        OFF_OVERLAP,
        CANARY_BYTES + 5 * PHASE_CHUNKS * CHUNK,
    );
    add(
        mode == "all" || mode == "control",
        "control",
        OFF_CONTROL,
        CHUNK * 64 + SPARSE * 512,
    );
    add(
        mode == "all" || mode == "pages",
        "pages",
        OFF_PAGES,
        PAGES_ITERS as u64 * PAGES_POOL_PAGES * SPARSE,
    );
    add(
        mode == "all" || mode == "depth",
        "depth",
        OFF_DEPTH,
        DEPTHS.len() as u64 * DEPTH_BYTES,
    );
    v
}

/// Total bytes this run reads, the MiB-granular span its start is drawn from,
/// the probability that the next run re-reads at least one of this run's
/// regions, and that largest single probability with its region's name.
///
/// The start is uniform in the span and every region sits at a fixed offset
/// from it, so region `i` overlaps the previous run's copy with probability
/// `min(1, 2*len_i/span)` and the two runs share at least one region with
/// probability `1 - prod(1 - p_i)`. Region reuse is not contamination: a
/// re-read byte only enters a number while the page cache still holds it, and
/// the canary is what tests that.
fn run_footprint(mode: &str, bytes: u64) -> (u64, u64, f64, (&'static str, f64)) {
    let layout = phase_layout(mode);
    let footprint: u64 = layout.iter().map(|(_, _, len)| *len).sum();
    let span = bytes.saturating_sub(REGION_BUDGET) >> 20;
    let mut worst = ("", 0.0f64);
    let mut none = 1.0f64;
    if span > 0 {
        for (name, _, len) in &layout {
            let p = (2.0 * *len as f64 / ((span << 20) as f64)).min(1.0);
            if p > worst.1 {
                worst = (name, p);
            }
            none *= 1.0 - p;
        }
    }
    (footprint, span, 1.0 - none, worst)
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

/// The cold-device probe estimate for a printed line. A run that took no probe
/// has no measurement, and printing `0.00 GB/s` would read as a device that
/// serves zero, so it says so instead.
fn device_ref_label(h: &Honesty) -> String {
    let probes = &h.device_probes;
    if probes.is_empty() {
        "not measured (no probe ran)".to_string()
    } else {
        let shown: Vec<String> = probes.iter().map(|g| format!("{g:.2}")).collect();
        format!("{:.2} GB/s (probes {})", h.device_ref(), shown.join("/"))
    }
}

fn print_honesty(h: &Honesty, ov: Option<&Overlap>, start: u64, bytes: u64, mode: &str) {
    let (footprint, span, reuse, worst) = run_footprint(mode, bytes);
    // A phase above the tripwire is faster than this device's own cold read can
    // honestly be scaled to, so it measured cached bytes. The tripwire is the
    // device's cold-read reference times the honest band, floored by the run's
    // warm-destination reference times the margin. Every fed rate is kept, so a
    // contaminated phase names itself and its number instead of dropping out.
    let limit = h.limit();
    let trips: Vec<&(String, f64, Regime)> = h
        .rates
        .iter()
        .filter(|(_, g, _)| *g > limit)
        .collect();
    let contaminated = !trips.is_empty();
    for (phase, g, regime) in &trips {
        eprintln!(
            "phase {phase} [{}] read {g:.2} GB/s > {limit:.2} GB/s tripwire ({}, device reference {}, warm reference {:.2} GB/s): CACHE-CONTAMINATION SUSPECTED",
            regime.label(),
            h.limit_basis(),
            device_ref_label(h),
            h.warm_ref,
        );
    }
    let verdict_invalid = |invalid: bool, contaminated: bool, trips: &[&(String, f64, Regime)]| {
        if invalid || contaminated {
            let mut why = Vec::new();
            if contaminated {
                let worst = trips.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                why.push(format!(
                    "{} read {:.2} GB/s > {:.2} GB/s tripwire (cache contamination suspected)",
                    worst.0, worst.1, limit
                ));
            }
            if invalid {
                why.push(format!("failed: {}", h.failures.join(", ")));
            }
            format!("INVALID: {}", why.join("; "))
        } else {
            "VALID".to_string()
        }
    };
    // The comparison the tripwire actually made: the peak against the warm-ref
    // tripwire, with the operator chosen from the result, not printed as `<=`.
    let peak_op = if h.peak <= limit { "<=" } else { ">" };
    println!(
        "honesty  cold-device reference {} | warm-destination reference {:.2} GB/s | contamination tripwire {:.2} GB/s ({})",
        device_ref_label(h),
        h.warm_ref,
        limit,
        h.limit_basis(),
    );
    match ov {
        Some(o) => {
            let spread_ok = o.spread <= 10.0;
            if !spread_ok {
                eprintln!(
                    "io-only spread {:.1}% > 10%: wide enough to suggest partial caching under memory pressure, which is why the minimum is the reported number; the verdict below turns on the tripwire and on content, not on this spread",
                    o.spread
                );
            }
            let overlap_real = o.verify_ok && o.ratio > 1.05 && o.pipelined_gbps <= limit;
            // A tripwire breach invalidates the run on its own, and so does a
            // content or canary failure, which reaches the verdict through
            // `h.invalid` (the overlap path used to drop it on the way to a
            // false VALID). A spread alone does not: under memory pressure a
            // slow or uneven run is the machine, not contamination, so it
            // prints its own line and the tripwire is the check that separates
            // the two.
            let verdict = if h.invalid || contaminated {
                verdict_invalid(h.invalid, contaminated, &trips)
            } else if overlap_real {
                "VALID: overlap is real".to_string()
            } else {
                "NO OVERLAP".to_string()
            };
            println!(
                "honesty  io-only spread {:.1}% (< 10% ok={spread_ok}) | peak read {:.2} {peak_op} {limit:.2} tripwire | serial io {:.2} GB/s | serial/pipelined {:.2}x (depth plus overlap; ideal wall {:.1} ms) | verdict {}",
                o.spread,
                h.peak,
                o.serial_gbps,
                o.ratio,
                o.ideal * 1e3,
                verdict,
            );
        }
        None => {
            println!(
                "honesty  peak read {:.2} {peak_op} {limit:.2} tripwire | verdict {}",
                h.peak,
                verdict_invalid(h.invalid, contaminated, &trips),
            );
        }
    }
    println!(
        "honesty  region start {} ({}) | read footprint {} of {} budget over {} span | next run re-reads one of these regions with probability {:.2} (largest: {} {:.2})",
        fmt_bytes(start),
        fmt_bytes(start % GIB),
        fmt_bytes(footprint),
        fmt_bytes(REGION_BUDGET),
        fmt_bytes(span << 20),
        reuse,
        worst.0,
        worst.1,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut path = DEFAULT_PATH.to_string();
    let mut prepare_only = false;
    let mut mode = "overlap".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prepare" => prepare_only = true,
            "--mode" => {
                i += 1;
                mode = args.get(i).expect("--mode needs a value").clone();
            }
            "--single-shot" => mode = "control".to_string(),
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
        bytes as f64 / GIB as f64,
        required as f64 / ram as f64,
    );
    if bytes < required {
        eprintln!("REFUSING: working set {ratio:.2}x RAM < 1.5x; a small file is a cache benchmark wearing an IO benchmark's label");
        std::process::exit(1);
    }

    let start = region_start(bytes);
    let mut h = Honesty {
        failures: Vec::new(),
        peak: 0.0,
        invalid: false,
        warm_ref: 0.0,
        device_probes: Vec::new(),
        rates: Vec::new(),
    };
    let mut ov: Option<Overlap> = None;

    warm_run(&path, start + OFF_WARM, &mut h);

    match mode.as_str() {
        "overlap" => ov = Some(overlap_run(&path, start + OFF_OVERLAP, &mut h)),
        "sweep" => sweep_run(&path, start + OFF_SWEEP, &mut h),
        "control" => control_run(&path, start + OFF_CONTROL, &mut h),
        "pages" => pages_run(&path, start + OFF_PAGES, &mut h),
        "depth" => depth_run(&path, start + OFF_DEPTH, &mut h),
        "all" => {
            // the canary and the overlap phases share one engine, as the contract's
            // run does; the other phases own their own engines and file slices.
            let mut io = Engine::open(&PathBuf::from(&path), geometry(CHUNK, RING, 1)).unwrap();
            let mut region = Regions::new(start + OFF_OVERLAP);
            if !canary_phase(&mut io, &mut region, &mut h) {
                h.fail("the page-cache canary premise");
            }
            sweep_run(&path, start + OFF_SWEEP, &mut h);
            let o = overlap_phases(&mut io, &mut region, h.warm_ref);
            note_overlap_rates(&mut h, &o);
            ov = Some(o);
            control_run(&path, start + OFF_CONTROL, &mut h);
            pages_run(&path, start + OFF_PAGES, &mut h);
            depth_run(&path, start + OFF_DEPTH, &mut h);
        }
        other => panic!("unknown --mode {other}"),
    }

    device_probe(&path, start + OFF_PROBE, &mut h);
    print_honesty(&h, ov.as_ref(), start, bytes, &mode);
    if h.invalid || h.peak > h.limit() {
        std::process::exit(1);
    }
}
