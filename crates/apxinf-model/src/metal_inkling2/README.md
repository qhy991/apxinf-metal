# Inkling-2 on Apple Metal

## Inkling-2-Small with disk streaming

**Experimental, pending device validation.** `oq4e-stream` is an explicit
text-only variant for the converted `Inkling-2-Small-oQ4e` layout. With
`model_type=inkling2`, omitting the variant or choosing `auto` fails before
weight loading. Mini keeps its resident path and its own defaults.
For Small, leave `APXINF_INKLING2_DENSE_QUANT`, `APXINF_INKLING2_HEAD_QUANT`
and `APXINF_INKLING2_KV_QUANT` unset. Requests to requantize these weights
or use Q8 KV fail before the first weight read.

### Inspect a local checkpoint

On Apple Silicon, use the pinned MLX 0.32.4 C++ SDK. Set `MODEL` to a
local directory containing `config.json`, the tokenizer and chat template,
`model.safetensors.index.json` and the unmodified main shards. Keep the files
unchanged while a model is open. The example uses the checkpoint template
with reasoning effort set to `none` and requests a direct text answer.

```sh
export MLX_ROOT=/path/to/mlx-0.32.4
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export MODEL=/path/to/Inkling-2-Small-oQ4e
export CARGO_TARGET_DIR=devlocal/inkling2-small-storage/cargo
cargo build --locked --release -p apxinf-model --features mlx --example inkling2_stream_run
example="$CARGO_TARGET_DIR/release/examples/inkling2_stream_run"
"$example" --inspect "$MODEL"
```

`--inspect` checks configuration, tensor names, shapes, data types, byte
ranges and tokenization. It reads the index and shard headers without
creating a Metal stream or reading tensor payloads. The 49-shard layout
contains 7,178,004,480 bytes of resident text tensors and 330,225,942,528
bytes of routed expert rows. These counts exclude vision and draft weights.
They do not predict peak process memory.

### Run a short example

Run only on a monitored machine with memory and storage headroom. A long
prefill can select every expert in a layer. The runtime does not enforce a
system memory or swap limit. Stop if memory pressure or swap grows.

```sh
"$example" --run "$MODEL" 'Write a detailed essay about the history of the Roman Empire.'

# Optional one-time full local NVMe packing (~314 GiB: 6.68 GiB resident.l3 + all 18,432 experts.l3):
"$example" --pack-l3 "$MODEL" /path/to/local-nvme-l3-dir

# Subsequent runs auto-detect the full packed store (read-only, zero external-SSD reads):
APXINF_INKLING2_NVME_CACHE_DIR=/path/to/local-nvme-l3-dir \
APXINF_INKLING2_MAX_TOKENS=4096 \
  "$example" --run "$MODEL" 'Write a detailed essay about the history of the Roman Empire.'
```

`--run` executes one greedy request with at most 128 input tokens and 32 output
tokens by default (`APXINF_INKLING2_MAX_TOKENS` up to `4096`). The example prints
the answer, token IDs and time to first token after loading. Decode rate uses
the intervals between successive token callbacks. There is no rate for fewer
than two tokens. In Rust, use `AutoModel::load_model` on `Device::Metal(0)` with
`LoadOptions.model_variant = Some("oq4e-stream".into())`. The example uses
the shared `LoadedModel::generate_streaming` entry.

### What runs on the device

* The non-looped text backbone has 48 layers. Attention, routing, global
  scales, embeddings and the output head remain resident. The first 40
  layers use NVFP4 expert rows with group size 16. The last eight use affine
  Q4 rows with group size 64 and per-group biases.
* **Direct 4 KiB-aligned `F_NOCACHE` I/O (`DirectFiles`)**: both the resident
  text load and streamed expert fills open shards with `F_NOCACHE` and
  `F_RDAHEAD=0`, using reusable 12 MiB 4 KiB-aligned per-lane bounce buffers
  for unaligned SafeTensors offsets so streaming does not double-buffer weights
  in the OS page cache.
* **Compiled non-MoE decode & split-overlap MoE combine (`APXINF_INKLING2_STREAM_COMPILED=1`)**:
  single-token decode reuses compiled `_pre` / `decode_attention` /
  `_post_route` / `_post_tail` graphs with fused `moe_swiglu_scaled` and
  split `m_hit + m_miss` `moe_combine_rows` overlap (hiding both hit expert
  GEMMs and hit weighted reduction inside `async_eval` behind NVMe I/O).
* **Three-tier exclusive expert cache + W-TinyLFU probation + entropy slot allocation**:
  * **L1 (`SlotArray` in Metal unified memory)**: preallocated per-layer
    `[capacity, ...]` MLX buffers directly indexed by `gather_qmm` with zero
    per-step allocation, auto-sized right below Metal's working-set cliff (`71`
    avg with L2 on external storage, or `82` avg / `3,936` slots with `L2=0`
    when local NVMe L3 is active on 96 GiB unified RAM) and managed by
    dual-timescale decayed LFU+LRU with W-TinyLFU probation admission
    (`ExpertSlots`).
  * **L2 (exclusive host-RAM victim cache)**: pre-allocated, page-touched host
    buffers outside Metal's working-set limit using contiguous `memcpy`
    promotions when streaming from slow external USB storage; automatically set
    to `0` when local NVMe L3 is enabled so L1 gets the full Metal working-set
    budget without host-RAM compression.
  * **L3 (opt-in persistent 4 KiB-aligned local NVMe cache)**: setting
    `APXINF_INKLING2_NVME_CACHE_DIR` caches both the `6.68 GiB` resident dense
    tensors (`resident.l3`, cutting cold load from `9.1 s` to `0.7 s`) and
    4 KiB-aligned `17.92 MiB` expert records (`experts.l3` + atomic
    fingerprint-bound LRU `index.bin`), served via zero-copy 2 MiB-striped
    `F_NOCACHE` `pread` at up to `13.0 GB/s` (~95% of internal NVMe bandwidth)
    with non-blocking async background persistence.
  * **Entropy-proportional per-layer capacities**: allocates the L1 and L2 slot
    budgets across the 48 layers using Inkling-2-Small's routing perplexity
    prior (`w^0.60`), giving broad early layers more slots and narrow late
    layers fewer slots.
  * **Prefill cache preservation & hit/miss GPU/I/O overlap**: cold prefill
    warms free L1/L2 slots; subsequent turns preserve warm L1/L2 decode experts
    without eviction while overlapping Metal compute (`async_eval`) on resident
    hits with `F_NOCACHE` reads into strictly disjoint victim slots.

### Runtime controls (`oq4e-stream`)

| Environment Variable | Default | Description |
| --- | --- | --- |
| `APXINF_INKLING2_EXPERT_SLOTS` | auto (`71` USB / `82` L3 on 96 GiB) | Average L1 Metal slots per layer (`0` disables cache; `8..=384`) |
| `APXINF_INKLING2_L2_SLOTS` | auto (`18` USB / `0` L3 on 96 GiB) | Average exclusive host-RAM L2 victim slots per layer (`0..=384`) |
| `APXINF_INKLING2_NVME_CACHE_DIR` | unset | Directory for persistent 4 KiB-aligned local NVMe L3 store (`resident.l3` + `experts.l3`); auto-adopts full `--pack-l3` capacity |
| `APXINF_INKLING2_NVME_CACHE_GB` | `128` (or existing `index.bin` size) | Disk budget in GiB for `experts.l3` (`1..=320`; `320` holds 100% of all `18,432` experts) |
| `APXINF_INKLING2_STREAM_COMPILED` | `1` | Set `0` to fall back to eager non-MoE decode |
| `APXINF_INKLING2_SLOT_POLICY` | `tinylfu` | W-TinyLFU probation admission (`legacy` disables probation) |
| `APXINF_INKLING2_MISS_PRUNE` | `0.0` | Opt-in cache-aware low-weight miss skipping (`0.0` = disabled/lossless; `0.06` achieves `99.22%` TF Top-1 at `L1=82`; range `0.0..=0.25`) |
| `APXINF_INKLING2_STREAM_NGRAM` | `0` | Opt-in zero-RAM N-gram copy speculative verify (`0` default off; `1` enables) |
| `APXINF_INKLING2_UNIFORM_SLOTS` | `0` | Set `1` to disable entropy-proportional per-layer slot sizing |
| `APXINF_INKLING2_IO_LANES` | `4` | Concurrent direct positional I/O worker lanes (`1..=16`) |
| `APXINF_INKLING2_NOCACHE` | `1` | Set `0` to allow OS page caching on shard descriptors |
| `APXINF_INKLING2_STREAM_STATS` | `0` | Set `1` to print hit rates, I/O time, and MLX peak on model drop |
| `APXINF_INKLING2_MAX_TOKENS` | `32` | Output token cap for `inkling2_stream_run` (`1..=4096`) |

### Device benchmark (96 GiB Apple M5 Ultra, checkpoint on external USB SSD @ 0.81 GB/s)

Measured cold-RAM (`sudo purge` before every run, greedy, zero MTP, zero swap):

#### 1. Pure external USB SSD (no local NVMe L3, 3 sequential turns: 128 + 32 + 32 tokens)

| Metric | Uncached `MTLIO` (`cf116fa9`) | Cached L1+L2 + Overlap (`oq4e-stream`) | Delta |
| --- | ---: | ---: | ---: |
| Turn 2 follow-up decode / total | `0.54 tok/s` / `131.74 s` | **`0.80 tok/s` / `100.82 s`** | **`+47.8%` decode / `-23.5%` time** |
| Turn 3 repeat decode / total | `0.53 tok/s` / `128.31 s` | **`1.09 tok/s` / `85.52 s`** | **`+104.5%` (`2.05×`) decode / `-33.3%` time** |
| Overall 3-turn wall time | `528.59 s` | **`467.34 s`** | **`-11.6%` (`-61.3 s`)** |
| External SSD reads (`disk4`) | `368.4 GB` | **`313.3 GB`** | **`-15.0%` (`-55.2 GB`)** |
| End OS file-backed cache | `75.77 GiB` | **`2.58 GiB`** | **`-96.6%`** |
| Host swapouts (`vm_stat`) | `1.69 MiB` | **`0.00 MiB`** | **Zero swap** |

#### 2. Full 100% local NVMe L3 store (`--pack-l3`, `18,432/18,432` experts, cold RAM, zero USB reads)

With the bundled 5-layer DSpark MTP drafter (`mtp.safetensors`, cached on local
NVMe as Q8 `draft_q8.l3` + compiled `L=2..=8` streamed verify + confidence-gated
`k_min=0` fallback + post-verify rejection demotion + adaptive whole-extent NVMe
reads + auto `L1=80`, `lanes=12`), structured generation (such as long SVG code)
achieves `~4.8–5.15 tok/cycle` with zero swap:

| Metric | Uncached USB (`cf116fa9`) | **NVMe L3 No-MTP (`L1=82`, `DISABLE_MTP=1`)** | **NVMe L3 + DSpark MTP Lossless (`MISS_PRUNE=0`)** | **NVMe L3 + DSpark MTP Opt-In Fast (`MISS_PRUNE=0.06`)** |
| --- | ---: | ---: | ---: | ---: |
| Cold model load (`resident.l3` + `draft_q8.l3`) | `9.13 s` | `0.72 s` (`12.7×`) | **`0.86–0.93 s` (`9.8–10.6×`)** | **`0.82–0.91 s` (`10.1×`)** |
| 3-turn prose wall (`128+32+32` tok) | `528.59 s` | `40.20 s` (`13.1×`) | **`39.41 s` (`13.4×`)** | **`35.86 s` (`14.7×`)** |
| Turn 1 (`128` tok) TTFT / decode (all / late) | `93.48 s` / `0.77 / 0.90 tok/s` | `6.49 s` / `8.63 / 9.79 tok/s` | `6.39 s` / `7.68 / 8.66 tok/s` | **`6.34 s` / `9.09 / 9.64 tok/s`** |
| Turn 3 (`32` tok warm) TTFT / decode | `70.28 s` / `0.53 tok/s` | `4.32 s` / `12.03 tok/s` | **`4.08 s` / `10.99 tok/s` (`20.7×`)** | **`4.07 s` / `13.96 tok/s` (`26.3×`)** |
| 128-tok Teacher-Forced Top-1 vs `cf116fa9` | reference | `127/128` (`99.22%`) | **`127/128` (`99.22%`)** | **`126/128` (`98.44%`)** |
| Long SVG (Pelican on bicycle, full EOS) | — | `9.47 tok/s` (`1,857` tok, `206.3 s`) | **`11.44 tok/s` (`2,277` tok, `tpc=5.15`, valid SVG)** | **`14.68 tok/s` (`1,678` tok, `125.0 s`, `tpc=4.76`, valid SVG)** |
| MLX peak / swapouts (`vm_stat`) | `—` / `1.69 MiB` | `74.02 GiB` / `0.00 MiB` | **`74.24 GiB` / `0.00 MiB`** | **`74.15 GiB` / `0.00 MiB`** |

Host routing remains a synchronization point between attention/router and
streamed expert fills. Set `APXINF_INKLING2_DISABLE_MTP=1` to bypass DSpark MTP
(restoring `L1=82` for purely single-token prose workloads). Images, long
contexts, sampling and serving remain outside this example's validation scope.

## Inkling-2-Mini with resident weights

Native Rust/MLX implementation of `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`),
following [Adding a New Model](../../../../doc/adding-a-new-model.md) and
[MLX Backend](../../../../doc/mlx-backend.md).

## Architecture Summary (`inkling2_loop_text`)
- Hidden size `2304`, `24` physical layers expanded to `48` layer visits via
  `loop_config` (`core_start: 6`, `core_end: 18`, `num_passes: 3`, `gate_rank: 64`).
- Attention: GQA (`24` Q heads, `8` KV heads, `head_dim: 128`) with sliding-window
  local layers (`sliding_window_size: 1024`, `sconv_kernel_size: 4`, fixed `O(1)`
  Ring-KV buffer), relative attention (`d_rel: 16`, `rel_extent: 1024`), QK/rel L2
  clipping, and log-scaling.
- MoE: `128` routed experts, `top-8`, `intermediate_size: 1152`, `route_scale: 8.0`,
  `mlp_gate_softcap: 4.0`, `mlp_up_softcap: 25.0`.
- Attention residuals: `n_layers_per_attn_res_block: 6` with `AttnResQuery`.
- Quantization & Speculation: `modelopt` NVFP4 / MXFP8 / affine Q4/Q8 mixed precision,
  3-layer fused DSpark MTP drafter + n-gram copy drafter, hoisted-`xstats` certified
  `Q6/g64` Cauchy-Schwarz LM-head screen (zero-copy shared with the draft LM head,
  saving `-608 MB` device weights), exact Gumbel-Max speculative sampling, atomic
  `ShortConv` + KV prefix-cache snapshots, and ragged continuous batching (`B=1..8`).

## Memory Footprint & Apple Silicon Selection Guide

Measured on Apple M5 Ultra unified memory (4-prompt OpenCode coding suite, `512` new
tokens, zero swap across all tiers up to `320K`):

| Mode | Peak RSS (1K–16K) | Peak RSS (128K / 320K) | Mean Decode (M5 Ultra) | Fidelity | Recommended Mac RAM |
| --- | ---: | ---: | ---: | --- | --- |
| **Default-Lossless** (`BF16 + MTP`) | **19.57 GB** | **28.5 / 35.7 GB** | **195.8 tok/s** (`157–269 tok/s`) | 100% bit-exact | **36–48 GB+** (up to 240K on 48 GB; 320K on 64–96 GB+) |
| `APXINF_INKLING2_DENSE_QUANT=q8` | **18.93 GB** | **27.8 / 35.0 GB** | **204.3 tok/s** (up to `356 tok/s`) | Opt-in Q8 dense | **36–48 GB** or **96 GB+** for peak single-stream speed |
| `APXINF_INKLING2_DENSE_QUANT=q4` | **18.93 GB** | **27.8 / 35.0 GB** | **187.2 tok/s** (`14.4–14.7 ms` cycle) | Opt-in Q4 dense | **36–48 GB** lowest per-cycle latency |
| `+ APXINF_INKLING2_KV_QUANT=q8` | **19.57 GB** | **26.5 / 31.9 GB** | ~195 tok/s | 100% token-exact @ 128K–320K | **48 GB Mac** running full **320K** context with zero swap |
| Ragged Batching (`B=4..8`) | ~22–28 GB | — | **261 tok/s** (BF16) / **276 tok/s** (Q8) | Bit-exact per-slot | **64–96 GB+** multi-user / multi-agent serving |

## Recommended Commands by Hardware Tier

```sh
# 36–48 GB Mac (M5 / M4 Pro 48 GB) — default bit-exact lossless (195.8 tok/s):
./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 48 GB Mac @ extreme 320K context (31.9 GB peak, zero swap, 100% token-exact):
APXINF_INKLING2_KV_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Analyze this long codebase context.'

# 48 GB or 96 GB+ Mac — maximum single-stream speed (204.3 tok/s mean, up to 356 tok/s):
APXINF_INKLING2_DENSE_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 96 GB+ Mac — multi-turn coding agent server with exact ShortConv+KV prefix reuse:
APXINF_INKLING2_PREFIX_CACHE=1 ./target/release/apxinf serve \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal
```

## Mini runtime switches
- `APXINF_INKLING2_MTP=0|1` (default `1`): enable or disable the 3-layer MTP speculative draft/verify loop.
- `APXINF_INKLING2_MTP_DEPTH=<n>` (default `7`): override MTP draft depth (`APXINF_INKLING2_ADAPTIVE=1` adjusts dynamically).
- `APXINF_INKLING2_DENSE_QUANT=bf16|q8|q4` (default `bf16`): opt-in affine group-64 quantization of dense attention projections.
- `APXINF_INKLING2_KV_QUANT=bf16|q8` (default `bf16`): opt-in symmetric Q8 global KV cache (`31.89 GB` peak @ 320K, 100% token-exact).
- `APXINF_INKLING2_SCREEN_MODE=q6|q8` (default `q6`): certified LM-head argmax screen (`q6` uses hoisted-`xstats` Cauchy-Schwarz `L2·L2` and zero-copy shares weights with the draft head).
- `APXINF_INKLING2_DRAFT_HEAD_BITS=6|8|4|0` (default `6`): draft LM-head bit width (`6` shares the `q6` verify screen weights with zero extra allocation).
- `APXINF_INKLING2_TREE_VERIFY=0|1` (default `0`): opt-in star-extended top-2 tree verification for low-acceptance prompts.
- `APXINF_INKLING2_PREFIX_CACHE=0|1` (default `0`): opt-in cross-request atomic KV + `ShortConv` prefix reuse (`8.79×–1395×` warm TTFT).
- `APXINF_INKLING2_DECODE_TRACE=0|1` (default `0`): log per-request decode path and MTP verifier statistics to `stderr`.
