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
use apxinf_io::{Engine, Extent, Geometry, Priority};

let mut io = Engine::open(
    "experts.bf16".as_ref(),
    Geometry { slot_bytes: 32 << 20, slot_count: 2, max_loads_per_batch: 8,
               priority: Priority::Normal },
)?;
let lease = io.submit(&[Extent::new(0, 0, 4 << 20)])?;
let cb = /* your Metal command buffer */;
lease.awaits().encode_wait(cb);           // on device: the bytes are ready
/* encode your kernels reading io.slot_view(&lease).buffer() */
lease.recycle_on(cb)?;                     // on device: the slot returns
```

The caller never names a Metal event, an event value, an IO command buffer, or a
slot index. Slot-reuse safety is on device: the IO command buffer for slot `s`,
generation `g`, waits for `consume[s] >= g-1` before its loads, so it cannot
overwrite bytes a consumer is still reading.

For a GPU-selected page list (sparse KV), bind a `DeviceSource`: a selection
kernel writes `[count][page_id...]` into `step.index_buffer()`, a dedicated
submitter thread expands the ids through a linear `PageTable` into the same
submission path, and the attention command buffer waits on `step.awaits()`.

## Block-size guidance (measured on this machine)

`loadBuffer` is byte-granular. Throughput is dominated by block size, not
batching: packing many non-contiguous 16 KiB loads into one command buffer
amortizes nothing, because the cost is per transfer. Measured on a 24 GiB
pattern file: 0.69 / 1.56 / 2.66 / 3.02 / 3.29 GB/s at 16 KiB / 64 KiB /
256 KiB / 1 MiB / 4 MiB, against a ~3.5 GB/s device ceiling. Weight streaming
wants the largest block the plan allows; sparse 16 KiB KV pages are
message-rate-bound at ~0.7 GB/s, so the lever there is selecting fewer pages,
coalescing physically adjacent pages, and keeping depth sufficient.

## Harness

`examples/io_bench.rs` measures overlap honestly: a working set larger than
RAM, disjoint regions per phase, a page-cache canary, a ceiling tripwire, and
per-chunk content verification. Run it on a prepared file:

```console
cargo run -p apxinf-io --release --features native --example io_bench -- \
    --file /var/tmp/apxinf-io-bench.bin --size 24GiB --prepare --mode all
```
