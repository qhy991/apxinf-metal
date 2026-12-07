# apxinf-io

Metal-native two-stage asynchronous block I/O for Apple silicon. Reads blocks
from the internal SSD straight into Metal buffers with `MTLIOCommandQueue`,
overlaps those reads with GPU compute through an on-device `MTLSharedEvent`
chain, and accepts its request list either from the CPU or from a GPU kernel.
One engine, one submission path, both consumers.

macOS aarch64 only, behind the `native` feature. Without it, or off macOS
aarch64, the crate still compiles and every constructor returns
`IoError::Unavailable`, so feature unification on a Linux/CUDA build never needs
an Apple SDK.

```toml
[dependencies]
apxinf-io = { path = "crates/apxinf-io", features = ["native"] }
```

## Usage

```rust
use apxinf_io::{Engine, Extent, Geometry};

let mut io = Engine::open(
    "experts.bf16".as_ref(),
    Geometry { slot_bytes: 32 << 20, slot_count: 2, max_loads_per_batch: 8 },
)?;
let lease = io.submit(&[Extent::new(0, 0, 4 << 20)])?;
let cb = /* your Metal command buffer */;
lease.awaits().encode_wait(cb);           // on device: the bytes are ready
/* encode your kernels reading io.slot_view(&lease).buffer() */
lease.recycle_on(cb)?;                     // on device: the slot returns
```

The caller never names a Metal event, an event value, an IO command buffer, or a
slot index. A lease has exactly two consuming fates, `wait` on the CPU and
`recycle_on` on the GPU, and dropping it resolves both of its events, so a
forgotten lease cannot wedge a device wait or leak a slot. Slot-reuse safety is
on device: the IO command buffer for slot `s`, generation `g`, waits for
`consume[s] >= g-1` before its loads, so it cannot overwrite bytes a consumer is
still reading.

For a GPU-selected page list (sparse KV), bind a `DeviceSource`: a selection
kernel writes `[count][page_id...]` into `step.index_buffer()`, a dedicated
submitter thread expands the ids through a linear `PageTable` into the same
submission path, and the attention command buffer waits on `step.awaits()`. The
expansion is bounds-checked against the file length on the device path, because
a page id past the end of the file is otherwise a silent wrong-destination read.

## One IO queue per process

A process gets exactly 16 `MTLIOCommandQueue` creations on this platform. The
17th is a black hole: the queue object is returned, `commit` succeeds, and the
completion handler never fires, with no error and an untouched destination. So
the crate keeps one process-wide queue, creates it lazily, and self-tests it on
the first `Engine::open` with a timed read, which turns a spent creation pool
into a diagnosable error instead of pending work that never completes.

## Read regimes (measured on this machine)

Absolute read rates here are only meaningful with the destination and the page
cache named. Measured with a standalone probe on a 24 GiB file, 4 MiB
sequential single-slot loads, per-read p50:

| destination state | per-read p50 | rate |
|---|---|---|
| cold, nothing had read that buffer | 1.27 ms | 3.13 GB/s |
| warm, the buffer was read in full just before | 0.65 ms | 6.2 GB/s |
| the bytes themselves are in the page cache | 0.33 ms | 12 GB/s |

A slot ring consumes a slot before reusing it, so this engine's steady-state
loads land in the middle row. `loadBuffer` is byte-granular, and throughput is
dominated by block size rather than by batching: packing many non-contiguous
16 KiB loads into one command buffer amortizes nothing, because the cost is per
transfer. Measured cold on the same file, 0.69 / 1.56 / 2.66 / 3.02 / 3.29 GB/s
at 16 KiB / 64 KiB / 256 KiB / 1 MiB / 4 MiB.

Random sparse pages are a different regime, and a worse one. Reading 16 KiB
pages scattered across a fresh region, one page in flight at a time, runs at
0.07-0.10 GB/s on this machine (0.35 in an earlier, less loaded session), five
times slower than sequential blocks of the same size. That is per-read latency,
not bandwidth, and the harness measures it with exactly one page in flight
because it verifies content before the next submit. The levers there are
selecting fewer pages, coalescing physically adjacent ones, and keeping enough
reads in flight; the block-size curve above does not bound it. Weight streaming
wants the largest block the plan allows.

## Harness

`examples/io_bench.rs` measures overlap and read rates honestly: a working set
larger than RAM, a fresh random region per run with disjoint regions per phase,
a page-cache canary, a region-reuse probability, per-phase content verification,
and a contamination tripwire scaled to the device's own cold read as the canary
measures it (a fixed ceiling was wrong both ways: below the warm-destination
regime the ring creates, and far above a slow external link). Every phase prints
its rate with its destination regime beside it.

```console
cargo run -p apxinf-io --release --features native --example io_bench -- \
    --file /var/tmp/apxinf-io-bench.bin --prepare
cargo run -p apxinf-io --release --features native --example io_bench -- --mode all
```

What it does not establish on this machine: an overlap factor. The identity
verdict moves between runs, the io reference pays a CPU copy per chunk that the
pipelined phase does not, and `serial` mixes a depth-1 io half with a deeper
compute half. The mechanisms are what the harness proves, and they are proven.

`DESIGN.md` in this directory is the design contract, including the accepted
deviations and the measurements behind them.
