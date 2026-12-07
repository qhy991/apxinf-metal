# apxinf-io — Metal-native two-stage block I/O engine

Synthesized design contract. Implemented as `crates/apxinf-io` in the apxinf-metal workspace.

Provenance: base is the arena's candidate A (`/tmp/arena-apxinf-io/candidate-opus/`), with grafts
from candidate B (`/tmp/arena-apxinf-io/candidate-sonnet/`) recorded in
`/Users/haiyan-infiniai/Agent4Kernel/.audit/apxinf-io-SYNTHESIS.md`. Every measured number below was
produced on this machine (MacBook Air M2, 16 GB, macOS 27.0.1, 16 KiB pages) by the probes in
`/Users/haiyan-infiniai/Agent4Kernel/.scratch-mtlio/`.

The engine reads blocks from the internal SSD straight into Metal buffers with `MTLIOCommandQueue`,
overlaps those reads with GPU compute through an on-device `MTLSharedEvent` chain, and accepts request
lists produced either by the CPU (weight streaming) or by a GPU kernel (sparse KV page selection). One
engine, one submission path, both consumers.

macOS aarch64 only. Native half copies the repo's existing seam: an Objective-C++ `native/bridge.mm`
compiled by `build.rs` through `cc`, exposed over a C ABI, gated by a `native` feature exactly like
`apxinf-coreml`.

```toml
[dependencies]
apxinf-io = { path = "crates/apxinf-io", features = ["native"] }
```

Without `native`, or off macOS aarch64, the crate still compiles and every constructor returns
`IoError::Unavailable`, so feature unification on a Linux/CUDA build never needs an Apple SDK.

## Measured facts this design is built on

| fact | measurement |
|---|---|
| `loadBuffer` is byte-granular | offsets 1, 4 KiB+1 and lengths 3, 16 KiB+1 all complete with byte-exact content, so no alignment field exists in the request model |
| device read ceiling | `pread` with `F_NOCACHE` on a 24 GiB file, 1 MiB / 4 threads = 3.49 GB/s |
| MTLIO reaches it at large blocks | 3.29 GB/s at 4 MiB chunks = 94% of the ceiling |
| block size dominates, batching does not | 0.69 / 1.56 / 2.66 / 3.02 / 3.29 GB/s at 16 KiB / 64 KiB / 256 KiB / 1 MiB / 4 MiB; 16 KiB is 0.63 GB/s with one command buffer in flight, so packing 64 non-contiguous 16 KiB loads into one command buffer amortizes nothing |
| a scattered 16 KiB read costs ~257 µs | `lat` over a 24 GiB file, p50 257 µs, p90 335 µs, rtt-equivalent 64 MB/s. This is the honest price of one sparse KV page |
| command overhead, not the SSD, sets the 16 KiB rate | 16 KiB measured 0.66 GB/s on a cache-resident 8 GiB file and 0.69 GB/s on a 24 GiB file |
| the on-device chain works | pipelined submit-while-computing measured 1.32x / 1.17x / 1.07x over read-then-compute at light / medium / heavy compute, content verified every chunk |
| an IO command buffer honors `waitForEvent` | its completion tracked a 27-38 ms GPU burn to within 30 µs over four rounds, with correct content. The on-device slot-reuse gate is therefore available |
| the GPU-to-CPU handshake costs ~71 µs | GPU writes, signals, CPU observes: p50 71 µs, p90 349 µs. So the device-produced list must cross the CPU once per batch, never once per page |
| CPU cost per IO command buffer | obtain + encode one load: 3.6 µs steady state. Commit + wait for a single 16 KiB load: 29 µs p50 |
| the page cache cannot be dropped | `/usr/sbin/purge` needs root. A phase that re-reads recently touched bytes measures RAM, which silently corrupted a first probe (identical IO measured 40.4 ms and 15.0 ms). Every honest number needs a working set larger than RAM |

Consequences the design absorbs rather than fights: weight streaming is bandwidth-bound and wants the
largest block the plan allows; sparse KV pages are message-rate-bound at ~0.7 GB/s, so the lever there
is selecting fewer pages, coalescing physically adjacent ones into a single larger load, and keeping
depth sufficient, not a tighter ring.

## Usage (caller's view)

Public nouns: `Engine`, `Geometry`, `Extent`, `Lease`, `SyncPoint`, `DeviceSource`, `SelectStep`.
The caller never names a Metal event, an event value, an IO command buffer, or a slot index.

### Call site 1 — KV page prefetch driven by a GPU-selected page list

The attention kernel decides which KV pages this step needs. The CPU never reads the scores and never
blocks waiting for the selection to be submitted.

```rust
use apxinf_io::{DeviceSourceConfig, Engine, Geometry, PageTable, Priority};

let mut io = Engine::open(
    "kv_cache.bin",
    Geometry { slot_bytes: 64 * 16 * 1024, slot_count: 4, max_loads_per_batch: 64,
               priority: Priority::High },
)?;
// 64 pages of 16 KiB per step, landing page k at dst offset k*16 KiB.
let mut src = io.bind_device_source(DeviceSourceConfig {
    index_capacity: 64,
    page_table: PageTable { base_offset: 0, page_bytes: 16 * 1024 },
})?;

// ---- per decode step ------------------------------------------------------
// (a) Lease the next step. Blocks only when the ring is full, never for data.
let mut step = src.next_step()?;

// (b) Selection kernel: reads the page table, writes [count][page_id...] into
//     step.index_buffer(), then signals. Its grid is bounded by index_capacity.
let sel = gpu.command_buffer();
encode_page_select(sel, step.index_buffer(), &scores, page_table_handle());
step.encode_signal(sel);
sel.commit();

// (c) Attention: wait for the fill on device, read the pages, release on device.
//     All three are encodable now, before the engine has submitted anything.
let attn = gpu.command_buffer();
step.awaits().encode_wait(attn);                     // encodeWaitForEvent(fill[slot], gen)
encode_sparse_attention(attn, step.slot_view().buffer(), step.index_buffer());
step.recycle_on(attn)?;                              // encodeSignalEvent(consume[slot], gen)
attn.commit();
attn.wait_until_completed();                         // the consumer's own pacing point

// (d) Overlap means a load may have failed while compute ran. The bytes are
//     authoritative only once the round completed cleanly.
match io.round_status(step)? {
    RoundStatus::Complete => accept_step(),
    other => discard_step_and_recover(other),
}
```

### Call site 2 — 100B-scale weight streaming, layer-ahead

Weights are variable-size extents planned by the CPU. Same engine, larger slots, no `DeviceSource`.

```rust
let mut io = Engine::open(
    "experts.bf16",
    Geometry { slot_bytes: 32 << 20, slot_count: 2, max_loads_per_batch: 8,
               priority: Priority::Normal },
)?;

// plan.batches() splits a layer's tensor list into batches that fit one slot,
// working against io.geometry().
let mut batches = plan.batches(io.geometry());
let mut ahead: Option<Lease> = batches.next().map(|b| io.submit(&b)).transpose()?;

for batch in batches {
    // Submit layer i+1's read BEFORE computing layer i.
    let next = io.submit(&batch)?;
    let cur = ahead.replace(next).expect("primed");

    let cb = gpu.command_buffer();
    cur.awaits().encode_wait(cb);                    // on-device: bytes are ready
    encode_layer(cb, io.slot_view(cur).buffer());    // GEMMs read the slot
    cur.recycle_on(cb)?;                             // on-device: slot returns
    cb.commit();
    cb.wait_until_completed();
    io.lease_error(&cur).map_or(Ok(()), Err)?;       // see the error contract
}
```

The GPU never waits on the CPU for data. The IO command buffer for slot `s` waits on
`consume[s]` before its loads (reuse gate), signals `fill[s]` after them, and the consumer's command
buffer waits on that signal and later signals the release. All of it on device.

### Call site 3 — the measurement harness

```console
$ cargo run -p apxinf-io --release --features native --example io_bench -- \
      --file /var/tmp/io-bench.bin --size 24GiB --prepare --mode all
file /var/tmp/io-bench.bin (24.0 GiB, pattern-verified, working set 1.5x RAM)
canary   re-read 64 MiB region: 41.2 ms then 3.1 ms (13.3x) => page cache ACTIVE, disjointness required
sweep    16 KiB 0.71 | 64 KiB 1.60 | 256 KiB 2.71 | 1 MiB 3.05 | 4 MiB 3.30  GB/s
overlap  io-only 3.22 | compute 25.4 ms/chunk | serial 2061.4 = io 1246.1 + compute 815.3
         pipelined 1562.9 ms (2.56 GB/s, 1.32x)  verify=ok  both modes
control  raw single-shot MTLIO at 4 MiB: 3.29 GB/s (the engine adds 3.6 us/buffer of CPU, ~0 on device)
pages    random 16 KiB, sampled without replacement, fresh region per iteration: 0.68 0.70 0.69 (median 0.69)
honesty  io-only spread 2.1% (< 10%) | peak read 3.30 <= 3.85 GB/s tripwire | verdict VALID
```

## Type sketch

Bodies are `not implemented`, tricky logic is `// TODO` pseudocode, doc comments state intent and
invariants. The type sketch was derived from the three call sites above; where a signature did not fit
a call site, the call site won.

### `src/lib.rs` — public surface

```rust
//! Two-stage asynchronous block I/O from SSD into Metal buffers.
//!
//! Invariants a reader can rely on without opening the native half:
//!  - A `Lease` names one ring slot and one generation. It has exactly two
//!    consuming fates, `wait` (CPU) and `recycle_on` (GPU), so the same lease
//!    cannot be both waited on and recycled. Dropping a lease resolves both of
//!    its events and reclaims the slot, so a forgotten lease cannot wedge a
//!    device wait or leak a slot.
//!  - Slot-reuse safety is on device. The IO command buffer for slot `s`,
//!    generation `g`, waits for `consume[s] >= g-1` before its loads, so it
//!    cannot overwrite bytes a consumer is still reading.
//!  - Generations per slot never decrease. Event values are never rewound.

mod engine;
mod error;
mod ffi;
mod lease;
mod request;
mod source;
mod bench;      // harness and probe support, documented as such

pub use engine::{Engine, Geometry, Priority, SlotView};
pub use error::{IoError, RoundStatus};
pub use lease::{Lease, SyncPoint};
pub use request::{DeviceSourceConfig, Extent, PageTable};
pub use source::{DeviceSource, SelectStep};

/// Opaque `id<MTLBuffer>`, shared storage. The MLX seam is a documented
/// follow-up; v1 consumers bind this pointer in their own Metal encoders.
#[derive(Copy, Clone)]
pub struct MetalBuffer(/* NonNull<c_void> */);

/// Opaque `id<MTLCommandBuffer>` owned by the consumer's own Metal code.
pub struct GpuCmdBuf(/* NonNull<c_void> */);
```

### `src/engine.rs`

```rust
/// Ring geometry, fixed at open. `slot_count * slot_bytes` is the whole memory
/// bound the ring imposes, plus one outstanding IO command buffer per slot.
pub struct Geometry {
    pub slot_bytes: u64,
    pub slot_count: u32,          // 2 for weights, 4..8 for deep KV prefetch
    pub max_loads_per_batch: u32, // loadBuffer calls per IO command buffer
    pub priority: Priority,
}
pub enum Priority { High, Normal, Low }

/// One engine = one file = one MTLIOCommandQueue + one MTLIOFileHandle + the
/// slot ring and its events. Opening the same path twice yields two
/// independent engines.
pub struct Engine { /* native handle, Geometry, file_len */ }
impl Engine {
    pub fn open(path: &Path, geometry: Geometry) -> Result<Engine, IoError>;
    pub fn geometry(&self) -> Geometry;
    pub fn file_len(&self) -> u64;

    /// Lease the next ring slot and encode this batch into it now. Validates
    /// every extent at this boundary against `file_len` and `slot_bytes`,
    /// rejects overlapping destination ranges, and rejects a batch larger than
    /// `max_loads_per_batch`. Returns `IoError::InvalidExtent` before any IO
    /// exists, or the sticky device error after a failure until `reset`.
    pub fn submit(&mut self, extents: &[Extent]) -> Result<Lease, IoError>;

    /// The slot buffer a lease landed in, for binding in the consumer's encoder.
    pub fn slot_view(&self, lease: Lease) -> SlotView;

    /// Terminal state of one lease's IO. `Pending` means still in flight.
    pub fn round_status(&self, lease: Lease) -> Result<RoundStatus, IoError>;

    /// The error a lease's IO produced, if any. Safe to call after the round.
    pub fn lease_error(&self, lease: &Lease) -> Option<IoError>;

    /// Best-effort `tryCancel` plus CPU-signalling both of the lease's events,
    /// so no already-encoded device wait can wedge. Consumes the lease.
    pub fn cancel(&self, lease: Lease) -> Result<(), IoError>;

    /// Clears the sticky error: enqueue a barrier, wait for outstanding IO
    /// command buffers, then accept submits again. Generations are NOT rewound.
    pub fn reset(&mut self) -> Result<(), IoError>;

    /// One device-produced request channel. One per engine in v1.
    pub fn bind_device_source(&mut self, cfg: DeviceSourceConfig)
        -> Result<DeviceSource, IoError>;
}

/// The slot a lease holds. `range` validates the span against `slot_bytes`, so
/// an out-of-slot destination span cannot be constructed from this view.
pub struct SlotView { /* MetalBuffer, slot_bytes */ }
impl SlotView {
    pub fn buffer(&self) -> MetalBuffer;
    pub fn bytes(&self) -> u64;
    pub fn range(&self, offset: u64, len: u64) -> Result<(u64, u64), IoError>;
}
// Drop enqueues a barrier, waits a bounded time for committed IO command
// buffers to retire, then releases the queue, file handle, and events.
// Callers wanting fast teardown cancel every outstanding lease first.
```

### `src/request.rs`

```rust
/// The single request primitive: a byte range of the source file into a byte
/// range of the slot buffer. `loadBuffer` was verified byte-exact at any
/// offset and length, so no alignment field exists.
pub struct Extent { pub file_offset: u64, pub dst_offset: u64, pub len: u64 }

/// Linear page mapping for device-produced lists: page id `p` becomes
/// `Extent { file_offset: base_offset + p * page_bytes,
///           dst_offset: p * page_bytes, len: page_bytes }`.
/// An indirection table is a documented follow-up, not v1.
pub struct PageTable { pub base_offset: u64, pub page_bytes: u64 }

pub struct DeviceSourceConfig {
    /// Page ids per selection round. Bounds the engine-owned index buffer at
    /// `index_capacity * 8 + 8` bytes, and must satisfy
    /// `index_capacity * page_table.page_bytes <= geometry.slot_bytes`.
    pub index_capacity: u32,
    pub page_table: PageTable,
}
```

### `src/lease.rs`

```rust
/// A lease on ring slot `slot` for generation `generation`. The extents for
/// that generation are in the slot before `fill[slot]` reaches `generation`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct Lease { /* slot: u32, generation: u64 */ }
impl Lease {
    /// The on-device wait, encodable before any IO exists. Clone freely; several
    /// command buffers may wait on one fill.
    pub fn awaits(&self) -> SyncPoint;

    /// Block the CPU until this generation completed, then release. Consumes.
    pub fn wait(self) -> Result<(), IoError>;

    /// Encode the release at the tail of the consumer's command buffer; the
    /// slot returns to the ring when that buffer completes. Consumes.
    pub fn recycle_on(self, gpu: GpuCmdBuf) -> Result<(), IoError>;

    /// Best-effort cancel; signals both events so nothing wedges. Consumes.
    pub fn cancel(self) -> Result<(), IoError>;
}
impl Drop for Lease {
    /// Unconsumed drop resolves both of the lease's events and reclaims the
    /// slot. A dropped lease can therefore never wedge an encoded wait or
    /// strand a slot, which is what makes double-use a compile error without
    /// adding a leak.
    fn drop(&mut self) { /* TODO: mark consumed, cancel, signal fill+consume */ }
}

/// An opaque on-device dependency, an event plus a value. A domain type, not a
/// transport type: the consumer says "wait here" and "release here" and never
/// names the event or the value.
#[derive(Clone)]
pub struct SyncPoint { /* event handle, value */ }
impl SyncPoint {
    pub fn encode_wait(&self, gpu: GpuCmdBuf);
    pub fn encode_signal(&self, gpu: GpuCmdBuf);
}
```

### `src/source.rs`

```rust
/// Reads a GPU-written page-id list and turns it into loads, on a dedicated
/// submitter thread. Owns its own index buffer; the ring it leases from is the
/// engine's, shared with CPU submits through the same slot-lease path.
pub struct DeviceSource { /* native handle, index_capacity, page_table */ }
impl DeviceSource {
    /// Lease the next step. Blocks only when the ring has no free slot, which
    /// bounds how far selection may run ahead of compute. Never blocks for data.
    pub fn next_step(&mut self) -> Result<SelectStep, IoError>;
}

/// One device-selected round. The consumer wires it into two command buffers.
pub struct SelectStep { /* Lease, slot view, index buffer */ }
impl SelectStep {
    /// Where the selection kernel writes `[u64 count][u64 page_id; capacity]`.
    /// Shared storage, so the submitter thread reads it after the signal.
    pub fn index_buffer(&self) -> MetalBuffer;

    /// The consumer's selection command buffer signals this after writing
    /// count and ids; that signal wakes the submitter thread for this step.
    pub fn encode_signal(&self, gpu: GpuCmdBuf);

    /// The fill wait for the attention command buffer, encodable immediately.
    pub fn awaits(&self) -> SyncPoint;

    /// The slot buffer the pages land in, page k at offset `k * page_bytes`.
    pub fn slot_view(&self) -> SlotView;

    /// Encode the release at the tail of the attention command buffer. Consumes.
    pub fn recycle_on(self, gpu: GpuCmdBuf) -> Result<(), IoError>;
}
impl Drop for SelectStep {
    /// Same rule as `Lease`: an unconsumed drop resolves both events and
    /// reclaims the slot, so a skipped step cannot wedge a wait.
    fn drop(&mut self) { /* TODO */ }
}
```

### `src/error.rs`

```rust
pub enum IoError {
    Unavailable,                     // no native feature, off macOS aarch64, or no device
    Open(String),                    // file handle or queue creation failed
    InvalidExtent(String),           // out of file, dst beyond the slot, overlapping dst,
                                     // too many loads, page table larger than the slot
    Device(String),                  // MTLIOCommandBuffer status was Error (sticky)
    Cancelled,
    Config(String),                  // shape mismatch at bind, e.g. slot too small for the table
}
pub enum RoundStatus { Pending, Complete, Cancelled, Failed }
```

### `src/ffi.rs` — the C seam (mirrors `native/bridge.h`)

```rust
extern "C" {
    fn apx_io_error() -> *const c_char;
    fn apx_io_engine_open(path: *const c_char, slot_bytes: u64, slot_count: u32,
                          max_loads: u32, priority: i32, out_file_len: *mut u64,
                          out: *mut Handle) -> i32;
    fn apx_io_engine_free(e: Handle);
    fn apx_io_submit(e: Handle, extents: *const ApxIoExtent, n: usize,
                     out: *mut ApxIoLease) -> i32;
    fn apx_io_round_status(e: Handle, l: ApxIoLease) -> i32;
    fn apx_io_lease_error(e: Handle, l: ApxIoLease, out_msg: *mut *const c_char) -> i32;
    fn apx_io_cancel(e: Handle, l: ApxIoLease, out_reclaimed: *mut i32);
    fn apx_io_reset(e: Handle) -> i32;
    fn apx_io_slot_buffer(e: Handle, slot: u32) -> *mut c_void;
    fn apx_io_encode_wait(e: Handle, cb: *mut c_void, l: ApxIoLease);
    fn apx_io_encode_signal(e: Handle, cb: *mut c_void, l: ApxIoLease, consume: i32);
    // device-produced request list
    fn apx_io_bind_source(e: Handle, capacity: u32, page_base: u64, page_bytes: u64,
                          out: *mut Handle) -> i32;
    fn apx_io_source_next_step(s: Handle, out: *mut ApxIoStep) -> i32;
    fn apx_io_source_index_buffer(s: Handle) -> *mut c_void;
    fn apx_io_source_encode_signal(s: Handle, cb: *mut c_void);
    fn apx_io_source_slot_buffer(s: Handle) -> *mut c_void;
    // harness and probe support (see `mod bench`)
    fn apx_io_gpu_queue_new(e: Handle) -> *mut c_void;
    fn apx_io_cmdbuf_new(q: *mut c_void) -> *mut c_void;
    fn apx_io_cmdbuf_commit(cb: *mut c_void);
    fn apx_io_cmdbuf_wait(cb: *mut c_void);
    fn apx_io_compile_msl(e: Handle, src: *const c_char, f: *const c_char,
                          out: *mut *mut c_void) -> i32;
    fn apx_io_buffer_new(e: Handle, bytes: u64) -> *mut c_void;
    fn apx_io_buffer_contents(b: *mut c_void) -> *const u8;
}
```

## Ring and event chain

**Slot ownership.** The engine owns `slot_count` shared-storage `MTLBuffer`s for its whole lifetime,
allocated at `open` and never freed until `Drop`. One generation of one slot carries exactly one batch.
Because the engine owns the destination memory, the reuse gate below protects the actual bytes rather
than a layout convention the caller must keep in step. This is the one structural difference from the
losing candidate, and it is what makes race-freedom a property of the engine.

**Per-slot events, generation values.**

| Event | Count | Signaled by | Waited by | Value |
|---|---|---|---|---|
| `fill[s]` | 1 per slot | the IO command buffer for slot `s`, after its loads | the consumer's command buffer, via `Lease::awaits` / `SelectStep::awaits`, as `encodeWaitForEvent` | the lease's generation |
| `consume[s]` | 1 per slot | the consumer's command buffer via `Lease::recycle_on`, `SelectStep::recycle_on`, or the CPU from `cancel`/`Drop`, as a max-guarded `signaledValue =` | the next IO command buffer encoded into slot `s`, as a leading `waitForEvent` | the generation it released |

Per-slot values are what make a fill wait encodable *before* the IO exists (the generation is known
from the lease), so the consumer never blocks for a ticket and the device list needs no CPU-side
rendezvous. Two events per slot, `2 * slot_count` in total, is the price.

**Reuse invariant.** When slot `s` is encoded for generation `g`, the IO command buffer's first action
is `waitForEvent(consume[s], g - 1)`, then the loads, then `signalEvent(fill[s], g)`. The load cannot
begin until the previous occupant's consumer released. Verified available: an IO command buffer honors
`waitForEvent`, tracking a 27-38 ms GPU burn to within 30 µs. `g - 1` for the first use is 0, which is
the event's initial value, so the first load never waits.

Because each slot owns its events and its generations increase, a CPU-side release is sound even when
releases land out of order across slots. A later slot's larger value can never appear on slot `s`'s
event. The max guard (`signaledValue = max(current, v)`) keeps a repeated release idempotent.

**CPU-side slot state.** Bookkeeping only, three states, no `Ready` and no `Consumed`, because those
are device facts the CPU has no business blocking on:

```
Free --lease--> Encoding --commit--> InFlight --completion handler--> Free
                     |
                     +--device error---------------------------------> Failed
```

The completion handler exists to retire the command buffer, so `maxCommandBufferCount = slot_count` is
never exceeded, and to record the terminal status for `round_status`. The hot path never calls
`waitUntilCompleted`.

**Submission order.** Every encoded batch passes through one native `encode_batch`, called by
`Engine::submit` and by the device source's submitter thread. One generation counter per slot is the
single source of truth for every dependency in the system.

## Device-produced request list

The GPU cannot encode `loadBuffer`; only the CPU can. The handshake has exactly one CPU crossing,
placed off the consumer's thread and amortized over a whole batch of pages (measured at ~71 µs for the
GPU-to-CPU leg, so one crossing per round is affordable and one per page is not).

1. `next_step` leases a slot for generation `g` and returns the step, whose index buffer the consumer
   writes into and whose fill wait the consumer can encode immediately.
2. The selection kernel writes `[count][page_id...]` into the shared index buffer and its command
   buffer signals `select_event` with the step's dense, engine-assigned value. The consumer never sees
   the value, so it cannot skip a sequence number.
3. A dedicated submitter thread wakes on that signal (a one-shot `MTLSharedEventListener`
   re-registered per round, or a blocking wait on older systems), reads count and ids from the shared
   index buffer (coherent, because the event orders the GPU's writes before the CPU's read), caps
   count at `index_capacity`, expands ids through the linear `PageTable` into the same `encode_batch`
   the CPU path uses, and commits the IO command buffer for the leased slot immediately. Because the
   slot was leased first, the thread never acquires a slot and never blocks on the ring.
4. The attention command buffer, already carrying `encodeWaitForEvent(fill[s], g)`, proceeds when the
   loads complete. Its kernel reads the count from the index buffer itself, so the CPU never reads the
   selection to size a dispatch.

**What bounds memory:** `slot_count * slot_bytes` of slot buffers, fixed at `open`; `index_capacity * 8
+ 8` bytes of index buffer per device source; at most `slot_count` outstanding IO command buffers;
and at most `slot_count` live leases, since a lease consumes a slot. Nothing grows with file size,
request count, or how far the selection races ahead. Backpressure is `next_step` blocking on a full
ring, which is a typed, consumer-visible blocking point rather than an engine-internal queue.

## Error, cancellation, lifecycle

- **Short file.** `open` freezes the length with `stat`. `submit` and page expansion both check
  `offset + len` against it, so an out-of-range extent is `IoError::InvalidExtent` before any IO exists
  and the ring is untouched. A stale length is an error, not silent truncation.
- **Failed load.** A non-`Complete` status is recorded for the lease and makes the engine sticky:
  further `submit` and `next_step` return `IoError::Device` until `reset`. The failed lease's `fill`
  and `consume` values are CPU-signalled, so an already-encoded device wait cannot wedge. Because
  overlap runs compute before the load's status is known, the consumer contract is compute
  optimistically, then consult `round_status` or `lease_error` before using the results: wasted work on
  failure, never wrong results.
- **Cancel and drop.** `cancel` and `Drop` do the same three things: best-effort `tryCancel`, CPU-signal
  both of the lease's events so any encoded wait resolves, and reclaim the slot. `tryCancel` is
  best-effort by nature; once enqueued to hardware the observed status is the truth, and the slot
  returns to the ring only when the status is no longer `Pending`. A dropped `SelectStep` whose
  selection kernel never ran is the same case: both events are signalled and the slot returns.
- **Repeated operations.** Two `submit` calls of identical extents mint two generations and both land
  correctly; no dedup, because dedup needs a cache and a policy, which is the KV cache's job.
  `wait`, `recycle_on`, and `cancel` consume the lease, so a second use is a compile error. A repeated
  `cancel` from the CPU path is a max-guarded no-op. `reset` never rewinds generations.
- **Reopening.** `open` on the same path twice yields two independent engines, each with its own
  queue, handle, and events. A file handle is retained until its last lease retires.
- **Teardown.** `Drop` enqueues a barrier, waits a bounded time for committed IO command buffers to
  retire, then releases everything. `cancel` every outstanding lease first for a fast teardown.

## Benchmark honesty (`examples/io_bench.rs`)

The page cache cannot be dropped on this machine, so the harness is built so that a cached byte cannot
enter a number, and so that contamination is detectable when it happens anyway.

1. **Working set larger than RAM.** The harness reads `sysctl hw.memsize` and refuses to run unless the
   file holds at least 1.5x physical memory (24 GiB on the 16 GB machine). It prints the ratio and
   exits non-zero below it, because a small file is a cache benchmark wearing an IO benchmark's label.
   `--prepare` writes the pattern file once and reuses it.
2. **Disjoint regions, read once.** Every phase and every repetition reads its own region, sized so
   that no byte is read twice in a run. This is stronger than re-reading the whole file, because it
   makes the phases comparable *and* cold. Cache-resident offsets are still available deliberately,
   through the `lat` mode, which reports them as such.
3. **Canary.** Before measuring, the harness reads a small region twice and asserts the second pass is
   at least 2x faster, proving the page cache is active here and that the disjointness discipline is
   necessary. If the canary fails, the harness says so instead of reporting numbers from a different
   regime.
4. **Ceiling tripwire.** The measured device ceiling is ~3.5 GB/s. Any read phase above 3.85 GB/s is
   flagged `CACHE-CONTAMINATION SUSPECTED` and the run is marked invalid. A genuine engine regression
   is slower than physics, not faster.
5. **Content verified in every phase.** Each chunk's leading bytes are checked against the file's
   `offset % 251` pattern, so a phase that measured stale contents or a short load fails loudly.
6. **Overlap separated from noise.** The four numbers are reported together: `io-only`, `compute-only`,
   `serial` split into its io and compute halves, and `pipelined` with `verify=ok`. Overlap is real iff
   `pipelined ~= max(io_only, sum(compute))` and `serial ~= io_only + sum(compute)`; a speedup with an
   unchanged `io_only` is overlap, and a speedup near 1 is no overlap, not a quiet win.
7. **Control beside the engine.** A raw `--single-shot` mode measures bare MTLIO with one command
   buffer and one wait, so the engine's own overhead is visible against the 3.29 GB/s at 4 MiB and
   0.69 GB/s at 16 KiB controls from the probes.
8. **Report minimums, discard spread.** `io_only` is repeated at least three times; the minimum is
   reported and a run whose spread exceeds 10% is discarded, because that spread is the signature of
   partial caching.

## Module map and file layout

```
crates/apxinf-io/
├── Cargo.toml        # feature "native" (default off); [build-dependencies] cc;
│                     # [[example]] io_bench with required-features = ["native"]
├── build.rs          # the apxinf-coreml guard copied exactly: early return without
│                     # CARGO_FEATURE_NATIVE, early return off macOS/aarch64,
│                     # cc::Build::new().cpp(true).std("c++20").file("native/bridge.mm")
│                     # with -fobjc-arc -fvisibility=hidden, link framework=Metal,
│                     # framework=Foundation, dylib=c++
├── README.md         # usage, the feature gate, and the measured block-size guidance
├── DESIGN.md         # this contract, shipped with the crate
├── native/
│   ├── bridge.h      # the C ABI above, ApxIoExtent, ApxIoLease, ApxIoStep,
│   │                 # thread-local apx_io_error()
│   └── bridge.mm     # ObjC++/ARC. Owns: MTLDevice via MTLCreateSystemDefaultDevice
│                     # (the same system device MLX uses), the MTLIOCommandQueue
│                     # (Concurrent, maxCommandBufferCount = slot_count,
│                     # maxCommandsInFlight = 0), the MTLIOFileHandle, the slot ring,
│                     # fill[s] and consume[s], the per-slot state machine, completion
│                     # handlers, the device-source submitter thread, page expansion,
│                     # and cancel/reset/drain.
├── src/
│   ├── lib.rs        # public surface and crate invariants
│   ├── engine.rs     # Engine, Geometry, SlotView over ffi
│   ├── request.rs    # Extent, PageTable, DeviceSourceConfig and validation
│   ├── lease.rs      # Lease, SyncPoint, and the ring's slot bookkeeping
│   ├── source.rs     # DeviceSource, SelectStep
│   ├── error.rs      # IoError, RoundStatus
│   ├── bench.rs      # gpu helpers for the harness and probes: Queue, GpuCmdBuf,
│   │                 # compile MSL, alloc shared, contents. Not the consumer API
│   └── ffi.rs        # extern "C" decls, Handle, repr(C) structs
├── examples/
│   └── io_bench.rs   # the honesty harness, and the end-to-end smoke test
└── tests/
    └── io_lifecycle.rs  # short file, failed load, cancel, drop, reopen, repeat
```

Workspace wiring: add `crates/apxinf-io` to `members` in the root `Cargo.toml`. Nothing in the
workspace depends on it in v1. It must build with `cargo build -p apxinf-io` (no features) and
`cargo build -p apxinf-io --features native`. Call-chain depth is three files, one hop each: consumer
code to `Engine` to `ffi` to `bridge.mm`.

The seam was proven end to end before this design was frozen. A throwaway crate in `/tmp/seamtest`
compiled `native/probe.mm` through `cc` with `-fobjc-arc`, linked Metal and Foundation, and read a
verified 16 KiB block from Rust through the C ABI on this machine.

## Open questions and risks

- Does `maxCommandBufferCount = slot_count` with `maxCommandsInFlight = 0` actually admit `slot_count`
  concurrent IO command buffers on the M2, or does the queue serialize and quietly turn a depth-8 ring
  into depth 2? The harness should vary `slot_count` and report achieved in-flight depth, and the sweep
  should show the throughput knee.
- Sparse 16 KiB pages are message-rate-bound at ~0.7 GB/s. A step that needs 2048 fresh pages costs
  roughly 46 ms of IO at that rate, which is far more than a decode step. Is the KV consumer's real
  volume much smaller (a cold tail behind a resident hot set), or does the protocol need page
  coalescing into larger contiguous loads before this is worth shipping?
- Is one device source per engine enough for the attention loop, or does multi-query batching want two
  index buffers double-buffered? Shaped as a v1 limit, not a guess.
- If a consumer's command buffer comes from a different Metal bridge (MLX), the `GpuCmdBuf` borrow is
  a `void*` for an `id<MTLCommandBuffer>`. Fine in process, and it is the seam most likely to break
  when the MLX integration lands. Worth a guard test before that work.
- `reset()` and a sticky device error are conservative. Does any consumer want to keep using an engine
  after a failed load, or is failing the step and reopening the engine the honest recovery?
- The write path, weight-format layout, and the MLX buffer seam are documented follow-ups. The MLX
  seam needs a new bridge entry in `apxinf-mlx` to hand out a writable pointer for an MLX array,
  which first requires establishing that MLX's buffers are shared storage on this platform.
