# Native Qwen-Image-2.1 on MLX

This Metal-specific module owns checkpoint interpretation, the text-to-image
schedule and per-request state for Qwen-Image-2.1. It implements
`ImageRuntime` with safe `apxinf-mlx` operations, without Python. The reference
is the mflux revision `f0bf9cf0506a2ae15115af1c72e3dc0093e41597` `QwenImage21`
txt2img path with `--low-ram`, on MLX 0.32.3.

Initial target: the mflux 4-bit export JoyFusionAI/Qwen-Image-2.1-MLX-4bit
revision `c78c0880dfa969d42a406e6abfadc2375bfa118d`: affine Q4/group-64 DiT
(32 blocks, width 4096), BF16 Qwen3-VL text encoder (36 layers) and F32 VAE
decoder. The weights are under the Qwen Research License, which permits
non-commercial use only; APXinf ships no weights.

The family admits batch one, **40 requested linear steps** at guidance 1, and positive sides
with a **TeaCache-style step cache on by default**: `ImageRequest.step_cache_ratio` unset
means the family default `0.25`, so a fraction of the solver steps reuses the previous
velocity instead of running the DiT (`0.0` disables it, `1.0` is rejected). On an M4 the
reference composition measured **206 s stock vs 144.8 s with the cache (1.42×)** and the
MPP (`auto`) composition stayed **bit-exact** at 189 s (1.09×).
The family admits batch one, 40 linear steps at guidance 1, and positive sides
that are multiples of 16 up to the RoPE table limit of 32768 pixels. Both
variants also require `(width / 16) * (height / 16) <= 174762` image tokens.
This is the MLP projection's signed-32-bit flattened-index limit:
`tokens * 12288 - 1 <= i32::MAX`. It also bounds the Q/K fusion grid and keeps
the existing FP32 scheduler's terminal rescale finite and nonzero. These are
execution bounds, not a memory-capacity or output-quality guarantee. Admission
checks the dimensions and checked token product before any request device work.
512 x 512, 1024 x 576 and the default 1024 x 1024 remain admitted; squares with
sides 8192, 16384 or 32768 are rejected. Empty prompts, other step counts,
negative prompts, true CFG, editing, ControlNet and LoRA are rejected or not exposed.

`model_variant=auto`, also the default when omitted, selects per MLX
architecture: on `applegpu_g16g` (M4) the fused image blocks below, elsewhere
the MPP selection described below. `model_variant=reference` skips both and
uses MLX quantized matmul for all Q4 projections. It changes neither
checkpoint interpretation nor the schedule, text encoder, compilation or VAE.
Select it from the CLI with `generate-image --model-variant reference`.
On a macOS guest whose Metal device is `Apple Paravirtual device`,
`air64_v27` stays outside that measured set, so `auto` keeps quantized
matmul. On a guest with 10 GiB RAM, the default 1024 x 1024 request wrote
an image.

- `weights.rs` checks every DiT and VAE decoder key, dtype and shape at load.
  For the text encoder it checks every tensor header at load and reads one
  decoder layer at a time per request. It loads the stored
  `rotary_emb.inv_freq` as mflux does, and skips the deterministic DiT buffers
  that mflux recomputes.
  All shards are checked for overflow-safe byte extents and complete,
  nonoverlapping SafeTensors data offsets before payload loading. The optional
  mflux export tag `quantization_level` must be the string `4` when present;
  it describes the global export, including its BF16 text and F32 VAE shards,
  rather than overriding individual tensor dtypes. Missing tags remain valid
  when the physical checkpoint contracts match. Text validation reads headers
  and file sizes only, preserving layer-at-a-time payload loading.
- `text.rs` applies the fixed system template, drops the system-prefix states
  and follows Qwen3-VL's FP32 norm, BF16 RoPE and FP32 attention rounding.
- `dit.rs` computes the text-prefix K/V once per request with the t = 0
  modulation row. The pure image-token forward is explicitly prepared twice
  on the actual first-step inputs. Its second evaluated velocity supplies the
  first solver update; steps 1 through 39 call it once each. There are exactly
  40 original BF16 solver updates and one initial noise realization. Preparation
  belongs to the request because the low-RAM path releases the transformer.
  Neither the scheduler nor the rollout is compiled. `ops.rs` keeps MLX
  `nn.silu` and `nn.gelu_approx` as shapeless compiled functions, preparing their
  BF16 rank-2/3 and FP32 rank-4 singleton/nonsingleton classes before first use.
- Image-token block projections decode Q4 to BF16 per call and use the
  MetalPerformancePrimitives GEMM when the token count is a multiple of 64 and
  at least 1024. Loading enables it only
  on the MLX architecture where it was measured faster, `applegpu_g16g` (M4),
  and only when a probe shows that it compiles and matches MLX quantized matmul
  bit for bit for all three projection shapes at 1024 rows, on seeded device data.
  Below that size MLX quantized matmul switches to another reduction (observed
  on M4 at 64 rows), which MPP does not reproduce. The probe does not qualify
  checkpoint weights, larger token counts or whole-image equality; this
  optimization still needs device and workload qualification. In `reference`,
  on other architectures, when the probe fails, below 1024 or for unaligned image
  token counts, and for the text prefix, projections use quantized matmul.
- Fused image blocks (`auto` on `applegpu_g16g`, image-token counts that are
  multiples of 64 in 1024..=4096; other counts use the path above). Each image
  block runs seven kernels from `apxinf-mlx`: `LayerNormModulate`; Q and K
  through `MppGemmHeadRmsRope` (BF16-rounded GEMM, head RMSNorm and RoPE in the
  epilogue, K with the cached text keys copied in front); V through
  `MppGemmHeadsWithPrefix`; SDPA; the output projection through
  `MppGemmDecodeQ4Rows`, which also decodes the MLP gate/up weight;
  `GatedResidualLayerNormModulate`; `MppGemmSwigluPairs`; and the MLP down
  projection through `MppGemmGatedResidual`. The broadcast modulation rows are
  read through their strides. After the text prefix, the only other reader of
  the image MLP's gate and up Q4 weights, each block's pair is interleaved in
  32-row pairs and replaces the originals, one block at a time, so the DiT keeps
  one copy. Requests outside the fused token range keep them separate. These
  kernels round differently from mflux: images are not bit-identical to
  `reference`, so qualification compares them with the reference
  implementation they reproduce and reports PSNR against mflux.
- `vae.rs` decodes in mflux's NCHW layout, tiled with 512 px tiles and 128 px
  overlap. FP32 tiles, weighted products and ordered overlap sums/counts remain
  on device. Each product is materialized before addition, and each replacement
  sum/count pair is evaluated before decoding another tile. Normalization,
  clipping and ties-to-even channel rounding also stay on device. Only final
  U32 channel values are downloaded and serialized to owned RGB8 bytes on host.
- `tables.rs` reproduces the NumPy float32 sin/cos used for the RoPE tables and
  the blending ramp; tests check recorded NumPy digests.

- `ane.rs` and `ane_sim.rs` run part of each image block's MLP on the Neural
  Engine through Core ML. **This is the default path**; set
  `APXINF_QWEN_IMAGE_ANE=0` to roll back to GPU-only.
  Rows `[GPU_ROWS(), 12288)` of gate/up and the matching columns of `out`
  become one compiled program per block, INT8 over the first 2560 output
  columns and FP16 over the rest, in token tiles of 1152. The GPU keeps the
  lower rows on the fused kernels and adds the two shares. Compiled programs
  are cached under `~/.cache/apxinf/ane/`, keyed on a manifest of the weights,
  the block index, the host model and the split, so a warm install takes about
  1.6 s against about 40 s cold. `ane_sim.rs` is measurement scaffolding that
  runs the same share on the GPU instead, for telling the split apart from
  what Core ML does inside the program; it is never a production path.

The split changes numerics by construction, which is the whole trade. On an
M4 it generates a 512x512 image in 97.8 s against 141.6 s GPU-only (-30.9%)
and a 1024x576 one in 246.5 s against 318.5 s (-22.6%), paired, same seed.
Against a GPU-only render of the same prompt it is not bit-identical, and the
difference concentrates on dense, high-contrast glyph edges.

**Known limitation: images that render dense text fail the project's
automatic quality gate, and ship anyway by owner override.** Under the frozen
`semantic-five-dim-v1` rubric, cases with no text in the image pass with a
wide margin (hottest 32x32 window 2.90 and 3.13 against a ceiling of 8.0,
PSNR above 50 dB). Posters whose text is part of the picture FAIL the
artifacts dimension:

| case | hottest 32x32 (ceiling 8.0) | PSNR | rubric |
|---|---|---|---|
| poster-zh-512x512 | 9.43 | 45.31 | FAIL |
| poster-zh-1024x576 | 18.77 | 38.02 | FAIL |
| poster-en-1024x576 | 21.66 | 34.47 | FAIL |

Lowering the Neural Engine's share to half the MLP does not fix it (18.55 and
13.48), and a GPU-only simulation of the same split places most of the
degradation inside the Core ML program rather than in the split itself.

The owner reviewed the renders side by side, judged the split's output
acceptable and in places preferable, and accepted the trade. **This is a
human override of a failing automatic gate**, the second on this project
after the step-cache change, and it is recorded here rather than resolved:
the measurement still says these images are degraded. The override then went
further, and this is the part to read before trusting the default: the split
was turned on for everyone, so **a caller who asks for nothing gets the
degradation above**. Nothing in the rubric changed to allow that, and no
verdict was softened.

**If your output depends on faithful lettering, set
`APXINF_QWEN_IMAGE_ANE=0` explicitly.** That is also the rollback, and it is
the one switch that restores the numerics this module shipped before the
split. The engine will not make that call for you, because the artifact
follows glyph density rather than anything a request declares, so there is no
property of a prompt it could read to decide (a CJK gate was tried twice and
refuted both times; `admission_does_not_read_the_prompt` is what keeps it
from coming back).

Three gates decide whether a request uses it, all before the programs are
installed, because the weight layout is chosen at load and a later request
cannot change it. A fourth, `APXINF_QWEN_IMAGE_ANE` itself, now admits by
default: unset means on, `0` means off, and anything else is refused by name
and keeps the GPU, so a typo for "off" never reads as "on".

- **Fused blocks.** The split extends the fused image blocks, so it is
  unavailable when those are not selected (`model_variant=reference`, or a GPU
  architecture they were not qualified on).
- **Expressible split.** `APXINF_QWEN_IMAGE_ANE_ROWS` overrides the default
  6656 rows. A value the builder cannot express is refused by name rather than
  silently replaced, so a measurement cannot be labelled with a split that did
  not run.
- **Memory.** The resident programs need about 2.9 GB, so admission requires
  reclaimable memory above `APXINF_QWEN_IMAGE_ANE_MIN_AVAIL_MB` (default
  4096). Swap use is logged but not gated: macOS shrinks the swap file lazily,
  so it stays high for minutes after the pressure that caused it is gone and
  would refuse runs that have the memory free.

### Why attention is not on the Neural Engine

The MLP columns are the only share worth moving, and that is a measured
result rather than an untried direction. Two ways of also moving attention
were implemented and refused on an M4:

- `to_out` columns of 8 of 32 heads: **+8.6%**. Its feed is the GPU's own
  attention output, by which time the GPU has nothing left to overlap, so it
  is transport-bound.
- whole heads, q/k/v and RMSNorm and RoPE and the text prefix and the masked
  softmax and that head's `to_out` rows: **+11.1%** at its best point. Its
  feed is the modulated norm, so the overlap is real, and it still loses. A
  head costs the Neural Engine about 3.46 ms and gives the GPU back about
  1.1 ms, flat across 4, 8 and 16 heads.

Two measured mechanisms explain it, and neither is visible in a probe of the
program on its own. A second Core ML program in the same block drops to 55%
of its standalone rate, and the MLP program beside it slows 11.3% although
nothing touched it, because the two crowd each other for weight bandwidth.
And each `predict` is a blocking host call, so once the host's serial Neural
Engine time exceeds the GPU's remaining queue, taking further work off the
GPU takes it off something that was already idle.

The rule those mechanisms turn into, for judging the next offload proposal
before implementing it, is in
[`doc/qwen-image-ane-offload/`](../../../../doc/qwen-image-ane-offload/).
Neither implementation is in this tree: both are routine rejects, and their
exact diffs and measurements live in the run archive that document points to.

Each refusal names itself on stderr and falls back to GPU-only, so a request
that did not take the split says why. A host without the memory therefore
degrades to GPU-only on its own rather than failing, and
`APXINF_QWEN_IMAGE_ANE=0` disables the split entirely.

Lifecycle: the DiT is loaded with the model, released before each VAE decode
and read again by the next request; the VAE decoder stays loaded. The image CLI
sets its process-wide MLX allocator cache limit to 1 GB before loading.
Library callers own this process policy and can configure it through
`apxinf_mlx::set_cache_limit` before loading a model. The family loader leaves
the caller's limit unchanged. The cache is cleared after text encoding and
after the DiT is released.
This matches the reference's weight-release boundaries. Device accumulation and integer
pixel finalization add bounded request-local arrays; their measured peak and
complete-request cost require source-bound qualification, not a claim of
identical memory usage.

Verification status: CPU tests cover the tables, admission, RoPE positions,
text-encoder tensor names and checkpoint detection. Image output against the
reference, memory and latency are measured on Apple M4 and reported in the PR;
other devices are listed as supported only after the same checks pass there.
