# `metal_inkling2` — Native Inkling-2-Mini on Apple Metal

Native Rust/MLX port scaffold for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`),
following [Adding a New Model](../../../../doc/adding-a-new-model.md) and
[MLX Backend](../../../../doc/mlx-backend.md).

## Architecture Summary (`inkling2_loop_text`)
- Hidden size `2304`, `24` physical layers expanded to `48` layer visits via
  `loop_config` (`core_start: 6`, `core_end: 18`, `num_passes: 3`, `gate_rank: 64`).
- Attention: GQA (`24` Q heads, `8` KV heads, `head_dim: 128`) with sliding-window
  local layers (`sliding_window_size: 1024`, `sconv_kernel_size: 4`), relative
  attention (`d_rel: 16`, `rel_extent: 1024`), QK/rel L2 clipping, and log-scaling.
- MoE: `128` routed experts, `top-8`, `intermediate_size: 1152`, `route_scale: 8.0`,
  `mlp_gate_softcap: 4.0`, `mlp_up_softcap: 25.0`.
- Attention residuals: `n_layers_per_attn_res_block: 6` with `AttnResQuery`.
- Quantization: `modelopt` NVFP4 / MXFP8 / oQ4e mixed precision + 3-layer MTP draft head.

## Remaining Port & Kernel Gaps (waiting on EngineTailor Stage-4 completion)
1. **MLX SDK version**: `apxinf-mlx` currently pins `0.32.3`; M5 Ultra NAX / NVFP4 /
   MXFP8 requires `0.32.4` (`build.rs` + `native/bridge.cpp` version gate update).
2. **Quantized MoE & Linear ops**: Expose `gather_qmm` / NVFP4 / MXFP8 / oQ4e
   packed matmul in `apxinf-mlx`.
3. **Custom Metal kernels**: Port finalized Stage-4 `native/` kernels (`kvstore`,
   `qknorm`, `rmsnorm_a`, `rmsnorm_b`, `rope_store`, `swiglu`, `fused_glue`, `sconv`).
4. **Weights & Model**: Implement `weights.rs` and `model.rs` (`LlmTrait` + MTP draft).
