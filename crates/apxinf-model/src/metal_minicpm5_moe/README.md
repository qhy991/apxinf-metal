# MiniCPM5-15B-A2.5B MoE on native MLX

This Metal module owns the MiniCPM5-15B-A2.5B architecture. It is a text-only
sparse Mixture-of-Experts model, distinct from the dense 2B family in
`metal_minicpm5/`; it does not import that family and does not share its
geometry.

The supported checkpoint is `openbmb/MiniCPM5-15B-A2.5B` revision
`7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6` (Apache-2.0, BF16). Its metadata
reports `model_type = "minicpm5_moe"`, which differs from the 2B checkpoint's
`llama`, so family detection by name is possible.

## Geometry

28 layers, hidden width 2048, vocabulary 130560. Attention is grouped-query:
32 query heads and 2 KV heads at head width 128, with full-depth RoPE
(`rope_theta = 5e6`). Layer 0 runs a dense MLP of width 8192
(`first_k_dense_replace = 1`); layers 1..28 route experts. Routing selects 16
of 160 experts with `moe_intermediate_size = 512` plus one shared expert, and
scales the routed sum by `routed_scaling_factor = 3.66`. Attention is gated:
the query projection also emits a sigmoid output gate, interleaved per head.
The output head is untied from the embedding.

The router projection is stored BF16 and promoted to FP32 for the routing
logits; the correction bias is stored FP32. Routing is sigmoid scoring, then a
top-k over the bias-shifted score whose weights come from the bias-free score,
renormalized before the scale. The checkpoint's `config.json` omits `n_group`,
`topk_group`, `norm_topk_prob` and `attention_bias`, so those pins carry the
reference class defaults of one group, renormalized weights and no attention
bias. Two or more groups, unrenormalized weights or an attention bias are all
rejected at load.

## Current state

`config.rs` validates the geometry and the routing invariants, `math.rs` owns
the family arithmetic and the routing reduction, `weights.rs` maps every text
tensor with a strict shape and dtype check plus an end-of-map leftover check,
and `model.rs` runs one eager forward pass over `LlmTrait`. The registry names
are `metal_minicpm5_moe` (what detection resolves `minicpm5_moe` to) and
`minicpm5_moe`. Seven device-free tests pass; `scripts/check_model_family_boundaries.sh`
passes.

Not yet done: no checkpoint has been loaded or run on this machine, so the
port has no numerical result against the reference. Weight loading also holds
every host tensor while uploading, so a full 15B load peaks near 58 GB across
host and device; a shard-at-a-time loader is the follow-up.

## Sources

Checkpoint configuration, tensor names, shapes and dtypes read from the pinned
revision's `config.json` and safetensors headers (see
`devlocal/minicpm5-15b-apxinf/`). Reference implementation: Hugging Face
transformers `MiniCPM5MoeForCausalLM` (transformers 5.26.0).
