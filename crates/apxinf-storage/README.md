# Streaming expert weights

The optional `expert-cache` feature adds a per-layer slot map, split hit/miss
overlap scheduling, non-uniform capacity planning, and parallel slice reads to
`apxinf-storage`. `DirectFileBackend` (`StorageKind::Direct`) is always
available to bypass OS page-cache double-buffering (`F_NOCACHE` + `F_RDAHEAD=0`
with 4 KiB-aligned bounce reads for unaligned ranges on macOS). The model still
chooses experts, owns the weight and scale buffers, and schedules device work.
Enabling the feature alone does not change model selection or inference.

For the DeepSeek V4.1 Flash oQ4e layout, create one `ExpertSlots` per layer
(for example uniform `ExpertSlots::new(384, 80, 24)?` or entropy-weighted
capacities via `allocate_layer_capacities`). A six-row verification step can
contain 36 routed IDs. If 12 of 36 distinct experts are resident, one fill
loads the remaining 24. With 25 misses, two fills load 24 and 1. Repeated
IDs share a slot and keep their positions in the returned vector.

## Integration

1. Open local read-only expert packs with `StorageKind::Direct`
   (`DirectFileBackend`) when resident slots hold the working set in unified
   memory, preventing redundant file-backed page cache from crowding out slot
   capacity.
2. Bind one cache to one immutable checkpoint, layer and set of slot buffers.
   Pass already routed IDs to `ensure` or `ensure_split`. Use `Phase::Decode`
   for speculative verification, including wide steps. Use `Phase::Prefill` for
   prompt loading.
3. With `ensure_split`, the `on_hits` callback runs after hits are pinned and
   victims are chosen, and strictly before `fill` writes any victim slot. The
   caller can dispatch device compute on all resident hits (and shared experts)
   in parallel with storage reads into strictly disjoint victim slots, then
   finish only the miss subset and reassemble route order.
4. For each `Fill`, look up the expert's weight and scale extents in the
   validated index and build one `ExpertSlice` per extent. Call `read_checked`
   to verify per-slice CRC32 on every read, or `read_unchecked` when reading
   from offline-verified, immutable (`0400`) local packs where hot-path
   software hashing is redundant. Both enforce bounds checks and execute in
   parallel through Rayon.
5. Submit the returned slot indices in route order. Keep them only until the
   next call on this layer. On error discard all attempted writes. Hits stay
   resident, evicted entries stay invalid, and a retry reloads every missing
   slice. Recreate the cache on buffer replacement or resize.

The eviction score combines recent and sustained use with half-lives of
8 and 64 calls. Each distinct expert receives one observation per call.
A prefill touching more distinct experts than the batch limit contributes
one eighth of an observation. Decode always contributes a full observation.
Ties evict the least recently used unprotected expert. Failed fills count
as access attempts but never publish partial weights.

## Verification

Run the portable tests with

```sh
cargo test --locked -p apxinf-storage --features expert-cache
```

On Apple Silicon macOS, exercise the native Metal I/O ring as well with

```sh
cargo test --locked -p apxinf-storage --features expert-cache,metal-native
```

The [integration tests](tests/experts.rs) cover bounded fills, hit/miss split
overlap, per-layer capacity allocation, `DirectFileBackend` aligned/unaligned
reads, failure recovery, and checked/unchecked parallel reads. A model runtime
must separately validate its checkpoint layout, device synchronization and
generation outputs.
