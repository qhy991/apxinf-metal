//! Native Qwen3 forward and request-owned KV state.
//!
//! Ordered RMSNorm/RoPE and the pure decoder-block boundary are adapted from
//! EngineTailor's MIT-licensed target 6d60bf84c949a0f1310f58007f25d206266f41cd,
//! enginetailor/models/mlx/m4/kernels.py. See README.md and LICENSE.engine-tailor.

use super::{
    config::{attention_width, PrefillChunk, PrefillPlan, Qwen3Config, Variant},
    weights::{HostWeight, LayerWeights, PackedBlock, Weights},
};
use crate::llm_trait::{
    LlmInput, LlmTrait, TextCompilationScope, TextPreparationState, TextPreparationStatus,
};
use apxinf_core::{Backend, Device, Error, Result, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_mlx::fusions::{Bf16QkTableRope, QkNormRope};
use apxinf_mlx::{Array, Compiled, MlxBackend, MlxDType, Stream};
use std::{
    collections::{HashMap, HashSet},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

/// `APXINF_QWEN3_DECODE_STAGES=1` splits every one-row step into host graph
/// construction and device evaluation on stderr. Device steps are evaluated
/// synchronously under the flag, so totals exclude async-lookahead overlap.
fn decode_stages_enabled() -> bool {
    std::env::var_os("APXINF_QWEN3_DECODE_STAGES").is_some_and(|value| value == "1")
}

fn err(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

fn norm(x: &Array, weight: &Array, epsilon: f32) -> Result<Array> {
    match weight.dtype() {
        MlxDType::BF16 if x.dtype() == MlxDType::BF16 => x.fast_rms_norm(weight, epsilon),
        MlxDType::F32 => {
            let f = x.cast(MlxDType::F32)?;
            let variance = f.mul(&f)?.mean(&[-1], true)?;
            let reciprocal = variance
                .add(&Array::scalar(x.stream(), epsilon, MlxDType::F32)?)?
                .rsqrt()?;
            f.mul(&reciprocal)?.mul(weight)?.cast(x.dtype())
        }
        _ => Err(err("unsupported Qwen3 prepared norm dtype pair")),
    }
}

fn rotate(x: &Array, cos: &Array, sin: &Array, dim: usize) -> Result<Array> {
    let half = Array::concat(
        &[
            &x.slice_axis(3, dim / 2, dim)?.neg()?,
            &x.slice_axis(3, 0, dim / 2)?,
        ],
        3,
    )?;
    // Both products are BF16 values before addition, matching the frozen oracle.
    x.mul(cos)?.add(&half.mul(sin)?)
}

fn swiglu(gate: &Array, up: &Array) -> Result<Array> {
    gate.mul(&gate.sigmoid()?)?.mul(up)
}

fn decode_mask(positions: &Array, index: &Array) -> Result<Array> {
    positions
        .less_equal(index)?
        .reshape(&[1, 1, 1, positions.shape()[0]])
}

#[derive(Clone)]
struct KvState {
    keys: Array,
    values: Array,
}

/// One model-local snapshot. Subsequent slice updates consume separate MLX
/// handles, leaving the cached prefix immutable.
#[derive(Default)]
struct PrefixCache {
    tokens: Vec<u32>,
    kv: Vec<KvState>,
}

impl PrefixCache {
    fn matched_len(&self, plan: PrefillPlan, prompt: &[u32]) -> usize {
        let limit = plan.reusable_len(self.tokens.len(), false);
        plan.chunks()
            .take_while(|r| r.end <= limit && self.tokens[r.clone()] == prompt[r.clone()])
            .last()
            .map_or(0, |r| r.end)
    }

    fn take_resized(&mut self, plan: PrefillPlan, zero: &Array) -> Result<Self> {
        let mut saved = std::mem::take(self);
        let len = plan.reusable_len(saved.tokens.len(), true);
        if len == 0 {
            return Ok(Self::default());
        }
        saved.tokens.truncate(len);
        // A slice alone would keep the old allocation alive after shrinking.
        let tail = zero.slice_axis(2, len, zero.shape()[2])?;
        let resize = |a: &Array| Array::concat(&[&a.slice_axis(2, 0, len)?, &tail], 2);
        for kv in &mut saved.kv {
            kv.keys = resize(&kv.keys)?;
            kv.values = resize(&kv.values)?;
        }
        Ok(saved)
    }
}

struct Seams {
    norm: Compiled,
    rope: Compiled,
    block: Option<Compiled>,
}

impl Seams {
    fn new(
        stream: &Stream,
        config: &Qwen3Config,
        decoder: bool,
        packed: Option<Rc<PackedBlock>>,
    ) -> Result<Self> {
        let eps = config.rms_norm_eps;
        let dims = config.head_dim;
        let norm = Compiled::new(stream, 1, move |a| {
            if a.len() != 2 {
                return Err(err("norm trace requires x and prepared weight"));
            }
            Ok(vec![norm(&a[0], &a[1], eps)?])
        })?;
        let rope = Compiled::new(stream, 1, move |a| {
            if a.len() != 3 {
                return Err(err("RoPE trace requires x, cos, sin"));
            }
            Ok(vec![rotate(&a[0], &a[1], &a[2], dims)?])
        })?;
        let c = config.clone();
        let block = if decoder {
            let table_rope = Bf16QkTableRope::new(stream)?;
            Some(Compiled::new(stream, 3, move |a| {
                decoder_block(a, &c, &table_rope, packed.as_deref())
            })?)
        } else {
            None
        };
        Ok(Self { norm, rope, block })
    }
}

/// Pure B=1/L=1 block. Weights, index, table row and KV state are explicit inputs.
/// No mutable request state, host readback, or model object is captured.
fn decoder_block(
    a: &[Array],
    c: &Qwen3Config,
    table_rope: &Bf16QkTableRope,
    packed: Option<&PackedBlock>,
) -> Result<Vec<Array>> {
    let Some([projections @ .., positions]) = a.get(10..) else {
        return Err(err("invalid Qwen3 decoder block operands"));
    };
    let (x, keys, values, index, cos, sin) = (&a[0], &a[1], &a[2], &a[3], &a[4], &a[5]);
    if x.shape() != [1, 1, c.hidden_size] || x.dtype() != MlxDType::BF16 {
        return Err(err("compiled Qwen3 block requires B1/L1/BF16"));
    }
    let n = norm(x, &a[6], c.rms_norm_eps)?;
    let dense = packed.and_then(|p| p.dense.as_ref());
    let (q, k, v, output, gate_up, down) = if let Some(p) = dense {
        // QKV and O have four operands each, SwiGLU five, down four.
        let inputs: &[Array; 17] = projections
            .try_into()
            .map_err(|_| err("invalid Qwen3 packed block operands"))?;
        let qkv = p.qkv.call_traced(&n, &inputs[..4])?;
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        (
            qkv.slice_axis(2, 0, q)?,
            qkv.slice_axis(2, q, q + kv)?,
            qkv.slice_axis(2, q + kv, q + 2 * kv)?,
            &inputs[4..8],
            &inputs[8..13],
            &inputs[13..],
        )
    } else {
        let [q, k, v, o, gate_up @ .., down] = projections else {
            return Err(err("invalid Qwen3 block projections"));
        };
        (
            n.matmul(q)?,
            n.matmul(k)?,
            n.matmul(v)?,
            std::slice::from_ref(o),
            gate_up,
            std::slice::from_ref(down),
        )
    };
    let q = norm(
        &q.reshape(&[1, 1, c.num_attention_heads, c.head_dim])?,
        &a[7],
        c.rms_norm_eps,
    )?
    .transpose(&[0, 2, 1, 3])?;
    let k = norm(
        &k.reshape(&[1, 1, c.num_key_value_heads, c.head_dim])?,
        &a[8],
        c.rms_norm_eps,
    )?
    .transpose(&[0, 2, 1, 3])?;
    let v = v
        .reshape(&[1, 1, c.num_key_value_heads, c.head_dim])?
        .transpose(&[0, 2, 1, 3])?;
    let (q, k) = table_rope.call(&q, &k, cos, sin)?;
    let keys = keys.slice_update(&k, index, &[2])?;
    let values = values.slice_update(&v, index, &[2])?;
    let width = positions.shape()[0];
    let mask = decode_mask(positions, index)?;
    let attention = q
        .sdpa(
            &keys.slice_axis(2, 0, width)?,
            &values.slice_axis(2, 0, width)?,
            (c.head_dim as f64).powf(-0.5) as f32,
            false,
            Some(&mask),
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, 1, c.num_attention_heads * c.head_dim])?;
    let attention = match dense {
        Some(p) => p.output.call_traced(&attention, output)?,
        None => attention.matmul(&output[0])?,
    };
    let hidden = x.add(&attention)?;
    let n = norm(&hidden, &a[9], c.rms_norm_eps)?;
    let activated = match (packed, gate_up) {
        (Some(op), inputs) => op.gate_up.call_traced(&n, inputs)?,
        (None, [gate, up]) => swiglu(&n.matmul(gate)?, &n.matmul(up)?)?,
        _ => return Err(err("invalid Qwen3 gate/up operands")),
    };
    let residual = match dense {
        Some(p) => p.down.call_traced(&activated, down)?,
        None => activated.matmul(&down[0])?,
    };
    let output = hidden.add(&residual)?;
    Ok(vec![output, keys, values])
}

pub struct Qwen3Model {
    config: Qwen3Config,
    variant: Variant,
    prefill_chunk: Option<PrefillChunk>,
    backend: MlxBackend,
    weights: Weights,
    seams: Option<Seams>,
    qk_fusion: Option<QkNormRope>,
    /// Fused `norm(x + residual)` for the post-attention site
    /// (`APXINF_QWEN3_FUSED_NORM=0` falls back to add + norm).
    rms_norm_add: Option<apxinf_mlx::RmsNormAdd>,
    activation: Compiled,
    initial_kv: Vec<KvState>,
    /// Fixed at load time, least recently used first.
    prefixes: Box<[PrefixCache]>,
    kv: Vec<KvState>,
    cos: Option<Array>,
    sin: Option<Array>,
    capacity: usize,
    position: usize,
    prepared_lengths: HashSet<usize>,
    decode_positions: HashMap<usize, Array>,
    invalid: Option<String>,
    stages: bool,
    stage_seq: usize,
}

impl Qwen3Model {
    pub fn new(
        config: Qwen3Config,
        tensors: HashMap<String, Tensor>,
        backend: Arc<dyn Backend>,
        variant: Variant,
    ) -> Result<Self> {
        config.validate_checkpoint_scope()?;
        Self::construct(config, tensors, backend, variant)
    }

    pub(super) fn construct(
        config: Qwen3Config,
        tensors: HashMap<String, impl HostWeight>,
        backend: Arc<dyn Backend>,
        variant: Variant,
    ) -> Result<Self> {
        config.validate()?;
        let prefill_chunk = PrefillChunk::from_env()?;
        let prefixes: Box<[PrefixCache]> =
            match std::env::var("APXINF_QWEN3_PREFIX_CACHE").as_deref() {
                Ok("0") | Err(std::env::VarError::NotPresent) => Box::new([]),
                Ok("1") => Box::new([PrefixCache::default()]),
                Ok("2") => Box::new([PrefixCache::default(), PrefixCache::default()]),
                _ => return Err(err("APXINF_QWEN3_PREFIX_CACHE must be 0, 1 or 2")),
            };
        if variant == Variant::MixedW8 || variant.lossless() {
            config.validate_checkpoint_scope()?;
        }
        let backend = backend
            .as_any()
            .downcast_ref::<MlxBackend>()
            .ok_or_else(|| err("Qwen3 native implementation requires an MLX backend"))?
            .clone();
        if variant.lossless() && !backend.stream().metal_caps().is_some_and(super::is_m4) {
            return Err(err(format!(
                "Qwen3 {} requires an Apple M4 (applegpu_g16g)",
                variant.name()
            )));
        }
        let weights = Weights::load(&config, tensors, backend.stream(), variant)?;
        let seams = if variant != Variant::Bf16Public {
            Some(Seams::new(
                backend.stream(),
                &config,
                variant.compiled_block(),
                weights.packed.clone(),
            )?)
        } else {
            None
        };
        let rms_norm_add = if std::env::var("APXINF_QWEN3_FUSED_NORM").map_or(true, |v| v != "0") {
            Some(apxinf_mlx::RmsNormAdd::new(
                backend.stream(),
                config.hidden_size,
            )?)
        } else {
            None
        };
        let qk_fusion = if variant == Variant::MixedW8 {
            Some(QkNormRope::new(backend.stream())?)
        } else {
            None
        };
        // mlx-lm's public swiglu is itself shapeless-compiled. Preserve that
        // boundary for both variants instead of introducing extra BF16 stores.
        let activation = Compiled::with_shapeless(backend.stream(), 1, true, |a| {
            if a.len() != 2 {
                return Err(err("SwiGLU expects gate and up arrays"));
            }
            Ok(vec![swiglu(&a[0], &a[1])?])
        })?;
        let mut model = Self {
            config,
            variant,
            prefill_chunk,
            backend,
            weights,
            seams,
            rms_norm_add,
            qk_fusion,
            activation,
            initial_kv: Vec::new(),
            prefixes,
            kv: Vec::new(),
            cos: None,
            sin: None,
            capacity: 0,
            position: 0,
            prepared_lengths: HashSet::new(),
            decode_positions: HashMap::new(),
            invalid: None,
            stages: decode_stages_enabled(),
            stage_seq: 0,
        };
        model.prepare(1, 0)?;
        Ok(model)
    }

    fn report_stage(&mut self, path: &str, rows: usize, build_ms: f64, eval_ms: f64) {
        self.stage_seq += 1;
        eprintln!(
            "{{\"kind\":\"decode_stage\",\"variant\":\"{}\",\"path\":\"{path}\",\"seq\":{},\"rows\":{rows},\"build_ms\":{build_ms:.4},\"eval_ms\":{eval_ms:.4}}}",
            self.variant.name(),
            self.stage_seq,
        );
    }

    pub fn variant(&self) -> &'static str {
        self.variant.name()
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Prepare a complete prompt and the requested decode capacity outside timing.
    /// Changing capacity is only supported on a fresh/reset request.
    pub fn prepare(&mut self, prompt_len: usize, max_new_tokens: usize) -> Result<()> {
        if let Err(error) = self.prepare_inner(prompt_len, max_new_tokens) {
            self.prepared_lengths.clear();
            self.decode_positions.clear();
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        Ok(())
    }

    fn prepare_inner(&mut self, prompt_len: usize, max_new_tokens: usize) -> Result<()> {
        let capacity = self.config.request_capacity(prompt_len, max_new_tokens)?;
        if let Some(reason) = &self.invalid {
            return Err(err(format!(
                "Qwen3 session invalidated: {reason}; reset first"
            )));
        }
        let plan = self.prefill_plan(prompt_len)?;
        let stream = self.backend.stream();
        if capacity != self.capacity || self.kv.is_empty() {
            if self.position != 0 {
                return Err(err("reset Qwen3 before changing its prepared KV capacity"));
            }
            self.kv.clear();
            self.initial_kv.clear();
            self.capacity = 0;
            self.prepared_lengths.clear();
            self.decode_positions.clear();
            let shape = [
                1,
                self.config.num_key_value_heads,
                capacity,
                self.config.head_dim,
            ];
            let zero = Array::zeros(stream, &shape, MlxDType::BF16)?;
            let prefixes = self
                .prefixes
                .iter_mut()
                .map(|cache| cache.take_resized(plan, &zero))
                .collect::<Result<Box<[_]>>>()?;
            let mut initial = Vec::with_capacity(self.config.num_hidden_layers);
            for _ in 0..self.config.num_hidden_layers {
                initial.push(KvState {
                    keys: zero.clone(),
                    values: zero.clone(),
                });
            }
            let dim = self.config.head_dim;
            let exponents = Array::arange(stream, 0., dim as f32, 2., MlxDType::F32)?
                .div(&Array::scalar(stream, dim as f32, MlxDType::F32)?)?;
            let inv_freq = Array::scalar(stream, 1., MlxDType::F32)?.div(
                &Array::scalar(stream, self.config.rope_theta, MlxDType::F32)?.pow(&exponents)?,
            )?;
            let positions = Array::arange(stream, 0., capacity as f32, 1., MlxDType::F32)?;
            let freqs = positions
                .reshape(&[capacity, 1])?
                .mul(&inv_freq.reshape(&[1, dim / 2])?)?;
            let angles = Array::concat(&[&freqs, &freqs], 1)?;
            let cos = angles
                .cos()?
                .cast(MlxDType::BF16)?
                .reshape(&[1, 1, capacity, dim])?;
            let sin = angles
                .sin()?
                .cast(MlxDType::BF16)?
                .reshape(&[1, 1, capacity, dim])?;
            let mut arrays: Vec<_> = initial
                .iter()
                .chain(prefixes.iter().flat_map(|cache| &cache.kv))
                .flat_map(|kv| [kv.keys.clone(), kv.values.clone()])
                .collect();
            arrays.extend([cos.clone(), sin.clone()]);
            stream.eval(&arrays)?;
            self.prefixes = prefixes;
            self.initial_kv = initial;
            self.kv = self.initial_kv.clone();
            self.cos = Some(cos);
            self.sin = Some(sin);
            self.capacity = capacity;
            self.prepared_lengths.clear();
        }
        self.warm_length(1)?;
        if prompt_len <= 2048 {
            self.warm_length(prompt_len)?;
        }
        for rows in plan.required_rows() {
            self.warm_length(rows)?;
        }
        self.warm_decoder()?;
        self.backend.stream().synchronize()?;
        Ok(())
    }

    fn prefill_plan(&self, prompt: usize) -> Result<PrefillPlan> {
        PrefillPlan::new(
            prompt,
            self.prefill_chunk
                .unwrap_or(if self.variant.compiled_block() {
                    PrefillChunk::Tokens2048
                } else {
                    PrefillChunk::Tokens512
                }),
        )
    }

    fn warm_length(&mut self, len: usize) -> Result<()> {
        if self.prepared_lengths.contains(&len) {
            return Ok(());
        }
        let activation_input = Array::zeros(
            self.backend.stream(),
            &[1, len, self.config.intermediate_size],
            MlxDType::BF16,
        )?;
        self.activation
            .prepare(&[activation_input.clone(), activation_input])?;
        if let Some(seams) = &self.seams {
            let s = self.backend.stream();
            let c = &self.config;
            let layer = &self.weights.layers[0];
            let x = Array::zeros(s, &[1, len, c.hidden_size], MlxDType::BF16)?;
            let cos = self.cos.as_ref().unwrap().slice_axis(2, 0, len)?;
            let sin = self.sin.as_ref().unwrap().slice_axis(2, 0, len)?;
            let mut warm = seams.norm.prepare(&[x.clone(), layer.input_norm.clone()])?;
            for (heads, weight) in [
                (c.num_attention_heads, &layer.q_norm),
                (c.num_key_value_heads, &layer.k_norm),
            ] {
                let n = Array::zeros(s, &[1, len, heads, c.head_dim], MlxDType::BF16)?;
                warm.extend(seams.norm.prepare(&[n.clone(), weight.clone()])?);
                warm.extend(seams.rope.prepare(&[
                    n.transpose(&[0, 2, 1, 3])?,
                    cos.clone(),
                    sin.clone(),
                ])?);
            }
            if len == 1 {
                if let Some(fusion) = &self.qk_fusion {
                    let q = Array::zeros(
                        s,
                        &[1, 1, c.num_attention_heads, c.head_dim],
                        MlxDType::BF16,
                    )?;
                    let k = Array::zeros(
                        s,
                        &[1, 1, c.num_key_value_heads, c.head_dim],
                        MlxDType::BF16,
                    )?;
                    let (q, k) = fusion.call(
                        &q,
                        &k,
                        &layer.q_norm,
                        &layer.k_norm,
                        &self.cos.as_ref().unwrap().slice_axis(2, 0, 1)?,
                        &self.sin.as_ref().unwrap().slice_axis(2, 0, 1)?,
                    )?;
                    warm.extend([q, k]);
                }
            }
            s.eval(&warm)?;
        }
        self.prepared_lengths.insert(len);
        Ok(())
    }

    fn warm_decoder(&mut self) -> Result<()> {
        let Some(block) = self.seams.as_ref().and_then(|seams| seams.block.as_ref()) else {
            return Ok(());
        };
        let stream = self.backend.stream();
        for end in (1..=self.capacity).step_by(256) {
            let width = attention_width(end, self.capacity);
            if self.decode_positions.contains_key(&width) {
                continue;
            }
            let positions = Array::arange(stream, 0., width as f32, 1., MlxDType::I32)?;
            let mut args = vec![
                Array::zeros(stream, &[1, 1, self.config.hidden_size], MlxDType::BF16)?,
                self.initial_kv[0].keys.clone(),
                self.initial_kv[0].values.clone(),
                Array::from_i32(stream, &[1], &[0])?,
                self.cos.as_ref().unwrap().slice_axis(2, 0, 1)?,
                self.sin.as_ref().unwrap().slice_axis(2, 0, 1)?,
            ];
            args.extend(self.weights.block_arrays(0)?);
            args.push(positions.clone());
            block.prepare(&args)?;
            self.decode_positions.insert(width, positions);
        }
        Ok(())
    }

    fn normalized(&self, x: &Array, weight: &Array) -> Result<Array> {
        match &self.seams {
            Some(s) => Ok(s.norm.call(&[x.clone(), weight.clone()])?.remove(0)),
            None => norm(x, weight, self.config.rms_norm_eps),
        }
    }

    fn rotated(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        match &self.seams {
            Some(s) => Ok(s
                .rope
                .call(&[x.clone(), cos.clone(), sin.clone()])?
                .remove(0)),
            None => rotate(x, cos, sin, self.config.head_dim),
        }
    }

    fn eager_layer(
        &self,
        x: &Array,
        n: &Array,
        layer: &LayerWeights,
        kv: &KvState,
        index: &Array,
        cos: &Array,
        sin: &Array,
        end: usize,
    ) -> Result<(Array, Array, KvState)> {
        let c = &self.config;
        let len = x.shape()[1];
        let q = layer
            .q
            .call(&n)?
            .reshape(&[1, len, c.num_attention_heads, c.head_dim])?;
        let k = layer
            .k
            .call(&n)?
            .reshape(&[1, len, c.num_key_value_heads, c.head_dim])?;
        let (q, k) = if len == 1 && self.qk_fusion.is_some() {
            self.qk_fusion
                .as_ref()
                .unwrap()
                .call(&q, &k, &layer.q_norm, &layer.k_norm, cos, sin)?
        } else {
            let q = self
                .normalized(&q, &layer.q_norm)?
                .transpose(&[0, 2, 1, 3])?;
            let k = self
                .normalized(&k, &layer.k_norm)?
                .transpose(&[0, 2, 1, 3])?;
            (self.rotated(&q, cos, sin)?, self.rotated(&k, cos, sin)?)
        };
        let v = layer
            .v
            .call(&n)?
            .reshape(&[1, len, c.num_key_value_heads, c.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        let keys = kv.keys.slice_update(&k, index, &[2])?;
        let values = kv.values.slice_update(&v, index, &[2])?;
        let k = keys.slice_axis(2, 0, end)?;
        let v = values.slice_axis(2, 0, end)?;
        let y = q
            .sdpa(&k, &v, (c.head_dim as f64).powf(-0.5) as f32, len > 1, None)?
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[1, len, c.num_attention_heads * c.head_dim])?;
        let y = layer.o.call(&y)?;
        let (hidden, n) = match self.rms_norm_add.as_ref() {
            Some(kernel) => kernel.call(x, &y, &layer.post_norm, c.rms_norm_eps)?,
            None => {
                let hidden = x.add(&y)?;
                let n = self.normalized(&hidden, &layer.post_norm)?;
                (hidden, n)
            }
        };
        let (gate, up) = layer.gate_up(&n)?;
        let activated = self.activation.call(&[gate, up])?.remove(0);
        let down = layer.down.call(&activated)?;
        Ok((hidden, down, KvState { keys, values }))
    }

    fn run(
        &mut self,
        tokens: &[u32],
        end: usize,
        emit_logits: bool,
    ) -> Result<(Option<Tensor>, Vec<KvState>)> {
        let s = self.backend.stream();
        let len = tokens.len();
        let ids = Array::from_i32(
            s,
            &[len],
            &tokens.iter().map(|&id| id as i32).collect::<Vec<_>>(),
        )?;
        let build_started = self.stages.then(Instant::now);
        let (output, pending) = self.run_graph(&ids, end, emit_logits)?;
        let build_ms = build_started.map(|t| t.elapsed().as_secs_f64() * 1000.);
        let output = output
            .map(|array| self.backend.from_array(array))
            .transpose()?;
        let mut required = Vec::with_capacity(pending.len() * 2 + 1);
        if let Some(output) = &output {
            required.push(self.backend.array(output)?);
        }
        required.extend(
            pending
                .iter()
                .flat_map(|kv| [kv.keys.clone(), kv.values.clone()]),
        );
        let eval_started = self.stages.then(Instant::now);
        self.backend.stream().eval(&required)?;
        if let (Some(build_ms), Some(eval_started)) = (build_ms, eval_started) {
            let eval_ms = eval_started.elapsed().as_secs_f64() * 1000.;
            self.report_stage("sync", len, build_ms, eval_ms);
        }
        Ok((output, pending))
    }

    fn run_graph(
        &mut self,
        ids: &Array,
        end: usize,
        emit_logits: bool,
    ) -> Result<(Option<Array>, Vec<KvState>)> {
        let s = self.backend.stream();
        let len = ids.numel();
        let mut x = self
            .weights
            .embed(ids)?
            .reshape(&[1, len, self.config.hidden_size])?;
        let index = Array::from_i32(s, &[1], &[self.position as i32])?;
        let cos = self
            .cos
            .as_ref()
            .unwrap()
            .slice_axis(2, self.position, end)?;
        let sin = self
            .sin
            .as_ref()
            .unwrap()
            .slice_axis(2, self.position, end)?;
        let mut pending = Vec::with_capacity(self.kv.len());
        let previous = std::mem::take(&mut self.kv);
        // The MLP residual is deferred: the next layer's input norm consumes
        // `hidden + down_out` through the fused add+norm kernel instead of a
        // separate `add` launch. `None` means the value is already summed (the
        // compiled BF16 block returns a complete layer output).
        let mut carry: Option<(Array, Option<Array>)> = None;
        for (idx, (layer, kv)) in self.weights.layers.iter().zip(previous).enumerate() {
            // The inherited block replacement applies only after prefill has
            // established request KV. A fresh single-token prompt keeps the
            // public attention boundary, just like a source KVCache with no keys.
            let (layer_input, layer_normed) = match carry.take() {
                None => {
                    let normed = self.normalized(&x, &layer.input_norm)?;
                    (x.clone(), normed)
                }
                Some((hidden, None)) => {
                    let normed = self.normalized(&hidden, &layer.input_norm)?;
                    (hidden, normed)
                }
                Some((hidden, Some(down))) => match self.rms_norm_add.as_ref() {
                    Some(kernel) => {
                        kernel.call(&hidden, &down, &layer.input_norm, self.config.rms_norm_eps)?
                    }
                    None => {
                        let summed = hidden.add(&down)?;
                        let normed = self.normalized(&summed, &layer.input_norm)?;
                        (summed, normed)
                    }
                },
            };
            if len == 1 && self.position > 0 && self.variant.compiled_block() {
                let mut args = vec![
                    layer_input.clone(),
                    kv.keys.clone(),
                    kv.values.clone(),
                    index.clone(),
                    cos.clone(),
                    sin.clone(),
                ];
                args.extend(self.weights.block_arrays(idx)?);
                args.push(self.decode_positions[&attention_width(end, self.capacity)].clone());
                let mut values = self
                    .seams
                    .as_ref()
                    .unwrap()
                    .block
                    .as_ref()
                    .unwrap()
                    .call(&args)?
                    .into_iter();
                let out = values.next().unwrap();
                carry = Some((out, None));
                pending.push(KvState {
                    keys: values.next().unwrap(),
                    values: values.next().unwrap(),
                });
            } else {
                let (hidden, down, state) = self.eager_layer(
                    &layer_input,
                    &layer_normed,
                    layer,
                    &kv,
                    &index,
                    &cos,
                    &sin,
                    end,
                )?;
                carry = Some((hidden, Some(down)));
                pending.push(state);
            }
        }
        let x = match carry.take() {
            None => x,
            Some((hidden, None)) => hidden,
            Some((hidden, Some(down))) => hidden.add(&down)?,
        };
        let output = if emit_logits {
            let logits = self
                .weights
                .project(&self.normalized(&x, &self.weights.final_norm)?)?
                .reshape(&[len, self.config.vocab_size])?;
            if self.weights.packed.is_some() && len == 1 && self.position > 0 {
                if self.variant == Variant::Bf16LosslessFull {
                    static DENSE: std::sync::Once = std::sync::Once::new();
                    DENSE.call_once(|| eprintln!("Qwen3 packed QKV, output and down active"));
                }
                static ACTIVE: std::sync::Once = std::sync::Once::new();
                ACTIVE.call_once(|| {
                    eprintln!("Qwen3 packed BF16 MetalInfer SwiGLU and tied head active")
                });
            }
            Some(logits)
        } else {
            None
        };
        Ok((output, pending))
    }

    fn validate_input(&self, token_ids: &[u32], start_pos: usize) -> Result<usize> {
        if let Some(reason) = &self.invalid {
            return Err(err(format!(
                "Qwen3 session invalidated: {reason}; reset required"
            )));
        }
        let end = self
            .position
            .checked_add(token_ids.len())
            .ok_or_else(|| err("Qwen3 position overflow"))?;
        if token_ids.is_empty()
            || start_pos != self.position
            || end > self.capacity
            || token_ids
                .iter()
                .any(|&id| id as usize >= self.config.vocab_size)
        {
            return Err(err("Qwen3 forward requires nonempty in-vocabulary IDs, matching position and prepared capacity"));
        }
        Ok(end)
    }

    fn execute(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        emit_logits: bool,
    ) -> Result<Option<Tensor>> {
        let end = self.validate_input(token_ids, start_pos)?;
        if !self.prepared_lengths.contains(&token_ids.len()) {
            return Err(err("Qwen3 input length was not prepared; call prepare or prewarm_decode before inference"));
        }
        match self.run(token_ids, end, emit_logits) {
            Ok((output, pending)) => {
                self.kv = pending;
                self.position = end;
                Ok(output)
            }
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }
}

impl crate::mlx_decode::DeviceDecode for Qwen3Model {
    fn stream(&self) -> &Stream {
        self.backend.stream()
    }
    fn decode(&mut self, token: &Array) -> Result<Array> {
        if self.invalid.is_some() || self.position >= self.capacity {
            return Err(err("Qwen3 decode requires valid prepared capacity"));
        }
        let end = self.position + 1;
        let build_started = self.stages.then(Instant::now);
        match self.run_graph(token, end, true) {
            Ok((Some(logits), pending)) => {
                let build_ms = build_started.map(|t| t.elapsed().as_secs_f64() * 1000.);
                self.kv = pending;
                self.position = end;
                if let Some(build_ms) = build_ms {
                    // Stage attribution evaluates the step synchronously; the
                    // returned arrays are unchanged and the driver's async
                    // evaluation of the sampled token becomes a no-op.
                    let eval_started = Instant::now();
                    let mut required = Vec::with_capacity(self.kv.len() * 2 + 1);
                    required.push(logits.clone());
                    required.extend(
                        self.kv
                            .iter()
                            .flat_map(|kv| [kv.keys.clone(), kv.values.clone()]),
                    );
                    if let Err(error) = self.backend.stream().eval(&required) {
                        self.invalid = Some(error.to_string());
                        return Err(error);
                    }
                    let eval_ms = eval_started.elapsed().as_secs_f64() * 1000.;
                    self.report_stage("device", 1, build_ms, eval_ms);
                }
                Ok(logits)
            }
            Ok(_) => Err(err("missing Qwen3 decode logits")),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }
    fn finish_decode(&mut self, outcome: crate::mlx_decode::DecodeFinish) -> Result<()> {
        if let Err(error) = self.backend.stream().synchronize() {
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        match outcome {
            crate::mlx_decode::DecodeFinish::PublishedPosition(position)
                if self.invalid.is_none()
                    && position <= self.position
                    && self.position - position <= 1 =>
            {
                self.position = position;
                Ok(())
            }
            crate::mlx_decode::DecodeFinish::Invalidated => {
                self.invalid
                    .get_or_insert_with(|| "greedy request failed or was abandoned".into());
                Ok(())
            }
            _ => {
                self.invalid = Some("invalid greedy rollback position".into());
                Err(err("invalid Qwen3 greedy rollback position"))
            }
        }
    }
}

impl LlmTrait for Qwen3Model {
    fn create_host_sampler(
        &self,
        spec: apxinf_core::TokenSamplingSpec,
    ) -> Result<Box<dyn apxinf_core::TokenSampler>> {
        use apxinf_core::{CpuBackend, SamplingBackend};
        let cpu = CpuBackend.create_token_sampler(spec)?;
        eprintln!("Qwen3 explicit CPU sampler, one logits row per draw");
        Ok(Box::new(self.backend.host_sampler(cpu)))
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn apxinf_core::TokenSampler>,
        params: &apxinf_core::TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn crate::llm_trait::TokenSequence + 'a>> {
        if self.variant != Variant::Bf16Public && crate::mlx_decode::enabled(params) {
            use crate::mlx_decode::GreedySequence;
            let first = self.backend.array(&first)?;
            let sequence = if self.variant == Variant::Bf16LosslessFull {
                GreedySequence::publish_first(self, first, prompt_end)?
            } else {
                GreedySequence::new(self, first, prompt_end)?
            };
            Ok(Box::new(sequence))
        } else {
            Ok(Box::new(crate::llm_trait::SyncTokenSequence::new(
                self, first, sampler, prompt_end,
            )))
        }
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        let implementation_ready = match self.variant {
            Variant::Bf16Public => true,
            Variant::Bf16Compiled | Variant::Bf16Lossless | Variant::Bf16LosslessFull => {
                self.seams.as_ref().is_some_and(|s| s.block.is_some())
            }
            Variant::MixedW8 => self.seams.is_some() && self.qk_fusion.is_some(),
        };
        let ready = self.invalid.is_none()
            && implementation_ready
            && self.capacity > 0
            && self.kv.len() == self.config.num_hidden_layers
            && self.initial_kv.len() == self.config.num_hidden_layers
            && self.cos.is_some()
            && self.sin.is_some()
            && self.prepared_lengths.contains(&1)
            && self
                .prepared_lengths
                .iter()
                .all(|&n| n > 0 && n <= self.capacity);
        let state = if self.invalid.is_some() {
            TextPreparationState::Invalidated
        } else if ready {
            TextPreparationState::Ready
        } else {
            TextPreparationState::Unprepared
        };
        let mut lengths: Vec<usize> = if ready {
            self.prepared_lengths.iter().copied().collect()
        } else {
            Vec::new()
        };
        lengths.sort_unstable();
        let mut scopes = Vec::new();
        if ready {
            // Public SwiGLU is itself compiled in the frozen source.
            scopes.push(TextCompilationScope::LocalSubgraphs);
            if self.variant.compiled_block() {
                scopes.push(TextCompilationScope::DecoderBlock);
            }
        }
        TextPreparationStatus {
            state,
            implementation: "metal_qwen3",
            variant: Some(self.variant.name()),
            compiled_scopes: scopes,
            prepared_prompt_tokens: None,
            prepared_sequence_lengths: lengths,
            kv_capacity: (self.capacity > 0).then_some(self.capacity),
            max_decode_rows: ready.then_some(1),
            error: self.invalid.clone(),
        }
    }

    fn load(
        _config: ModelConfig,
        _weights: HashMap<String, Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(err("Qwen3 requires its checkpoint config with explicit head_dim; use AutoModel or Qwen3Model::new"))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.execute(token_ids, start_pos as usize, true)?
            .ok_or_else(|| err("missing Qwen3 logits"))
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(err("Qwen3 does not support images"));
        }
        self.validate_input(input.token_ids, 0)?;
        let plan = self.prefill_plan(input.token_ids.len())?;
        // Check the entire schedule before consuming any part of the prompt.
        if !plan
            .required_rows()
            .iter()
            .all(|rows| self.prepared_lengths.contains(rows))
        {
            return Err(err("Qwen3 prefill schedule was not prepared"));
        }
        // max_by_key picks the most recent snapshot on an equal-length hit.
        if let Some((slot, matched)) = self
            .prefixes
            .iter()
            .enumerate()
            .map(|(i, cache)| (i, cache.matched_len(plan, input.token_ids)))
            .max_by_key(|&(_, len)| len)
        {
            let slot = if matched == 0 {
                // A resize can empty either slot.
                self.prefixes
                    .iter()
                    .position(|p| p.tokens.is_empty())
                    .unwrap_or(0)
            } else {
                slot
            };
            self.prefixes[slot..].rotate_left(1);
            let cache = self.prefixes.last_mut().unwrap();
            self.position = matched;
            if self.position > 0 {
                self.kv.clone_from(&cache.kv);
                static HIT: std::sync::Once = std::sync::Once::new();
                HIT.call_once(|| eprintln!("Qwen3 reused {} prefix tokens", self.position));
            }
            if self.position > 0 && self.position == plan.prefix_len {
                // A shorter aligned hit has no chunks left to refresh the snapshot.
                // Only these IDs can be matched again. Attention excludes later KV rows.
                cache.tokens.truncate(self.position);
            } else {
                *cache = PrefixCache::default();
            }
        }
        let reused = self.position;
        for range in plan.chunks().skip_while(|r| r.end <= reused) {
            self.execute(&input.token_ids[range], self.position, false)?;
        }
        if let Some(cache) = self.prefixes.last_mut() {
            if cache.tokens.len() < plan.prefix_len {
                cache.tokens = input.token_ids[..plan.prefix_len].to_vec();
                cache.kv.clone_from(&self.kv);
            }
        }
        self.execute(&input.token_ids[plan.prefix_len..], self.position, true)?
            .ok_or_else(|| err("missing Qwen3 prefill logits"))
    }

    fn backend(&self) -> &dyn Backend {
        &self.backend
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn reset(&mut self) {
        self.kv = self.initial_kv.clone();
        self.position = 0;
        self.invalid = None;
    }
    fn prewarm_decode(&mut self, prompt_len: usize, max_new_tokens: usize) {
        if let Err(error) = self.prepare(prompt_len, max_new_tokens) {
            self.invalid = Some(error.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::MAX_CONTEXT;
    use super::*;
    use half::bf16;

    #[test]
    fn cpu_decode_mask_includes_current_position_and_excludes_padding() {
        let stream = Stream::cpu().unwrap();
        for (position, width) in [(0, 256), (255, 256), (256, 512), (40959, 40960)] {
            let index = Array::from_i32(&stream, &[1], &[position]).unwrap();
            let positions = Array::arange(&stream, 0., width as f32, 1., MlxDType::I32).unwrap();
            let mask = decode_mask(&positions, &index).unwrap().to_bytes().unwrap();
            assert!(mask[..=position as usize].iter().all(|&value| value == 1));
            assert!(mask[position as usize + 1..]
                .iter()
                .all(|&value| value == 0));
        }
        assert_eq!(attention_width(1, 2048), 2048);
        for end in 1..=40960 {
            let width = attention_width(end, 40960);
            assert!(width >= end && width - end < 256);
        }
    }

    fn tiny(variant: Variant) -> Qwen3Model {
        let config = Qwen3Config::from_json(
            r#"{
            "model_type":"qwen3", "hidden_size":8, "intermediate_size":16,
            "num_hidden_layers":2, "num_attention_heads":2, "num_key_value_heads":1,
            "head_dim":8, "vocab_size":16, "max_position_embeddings":40960,
            "rms_norm_eps":0.000001, "rope_theta":1000000,
            "tie_word_embeddings":true, "hidden_act":"silu"}"#,
        )
        .unwrap();
        let mut weights = HashMap::new();
        let mut insert = |name: String, shape: &[usize], norm: bool| {
            let n = shape.iter().product();
            let values: Vec<_> = (0..n)
                .map(|i| {
                    bf16::from_f32(if norm {
                        1.
                    } else {
                        ((i * 7 + 3) % 37) as f32 / 37. - 0.5
                    })
                })
                .collect();
            weights.insert(name, Tensor::from_bf16(shape.to_vec(), &values).unwrap());
        };
        insert("model.embed_tokens.weight".into(), &[16, 8], false);
        insert("model.norm.weight".into(), &[8], true);
        for i in 0..2 {
            for suffix in [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ] {
                insert(format!("model.layers.{i}.{suffix}.weight"), &[8], true);
            }
            for (suffix, shape) in [
                ("self_attn.q_proj", [16, 8]),
                ("self_attn.k_proj", [8, 8]),
                ("self_attn.v_proj", [8, 8]),
                ("self_attn.o_proj", [8, 16]),
                ("mlp.gate_proj", [16, 8]),
                ("mlp.up_proj", [16, 8]),
                ("mlp.down_proj", [8, 16]),
            ] {
                insert(format!("model.layers.{i}.{suffix}.weight"), &shape, false);
            }
        }
        Qwen3Model::construct(
            config,
            weights,
            Arc::new(MlxBackend::new(0).unwrap()),
            variant,
        )
        .unwrap()
    }

    fn values(model: &Qwen3Model, tensor: &Tensor) -> Vec<f32> {
        model.backend.to_cpu(tensor).unwrap().to_f32_vec().unwrap()
    }

    fn check_prefix(
        cached: &mut Qwen3Model,
        plain: &mut Qwen3Model,
        ids: &[u32],
        budget: usize,
        skipped: usize,
    ) {
        let run = |model: &mut Qwen3Model| {
            model.reset();
            model.prepare(ids.len(), budget).unwrap();
            assert_eq!(model.position(), 0);
            for cache in &model.prefixes {
                for kv in &cache.kv {
                    assert_eq!(kv.keys.shape()[2], model.capacity());
                    assert_eq!(kv.values.shape()[2], model.capacity());
                }
            }
            let before = model.backend.stream().counters().eval_calls;
            let logits = model.prefill(LlmInput::text(ids)).unwrap();
            let calls = model.backend.stream().counters().eval_calls - before;
            assert_eq!(model.position(), ids.len());
            let next = model.forward(&[4], ids.len() as u32).unwrap();
            (calls, values(model, &logits), values(model, &next))
        };
        let (requests, logits, next) = run(plain);
        let (actual, got, continuation) = run(cached);
        assert_eq!(requests, actual + skipped);
        assert_eq!(got, logits);
        assert_eq!(continuation, next);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn interleaved_prefixes_survive_resize_and_evict_least_recent() {
        let mut cached = tiny(Variant::Bf16Compiled);
        let mut plain = tiny(Variant::Bf16Compiled);
        cached.prefixes = Box::new([PrefixCache::default(), PrefixCache::default()]);
        plain.prefixes = Box::new([]);
        cached.prefill_chunk = Some(PrefillChunk::Tokens512);
        plain.prefill_chunk = cached.prefill_chunk;
        let mut check = |ids: &[u32], budget, skipped| {
            check_prefix(&mut cached, &mut plain, ids, budget, skipped)
        };
        let mut a = vec![1; 1540];
        let b = vec![2; 1540];
        let c = vec![3; 1540];
        check(&a, 40, 0);
        check(&b, 300, 0);
        a[1537] = 7;
        check(&a, 40, 3);
        check(&b, 40, 4);
        check(&c, 40, 0); // Evicts A.
        check(&b, 40, 4);
        check(&a, 40, 0);
        a[600] = 5;
        check(&a, 40, 1); // Refreshing A must leave B intact.
        check(&b, 300, 4);
        check(&c, 300, 0);
        check(&a, 300, 0);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn prefix_snapshot_reuses_matching_chunks_across_capacities() {
        let mut cached = tiny(Variant::Bf16Compiled);
        let mut plain = tiny(Variant::Bf16Compiled);
        cached.prefixes = Box::new([PrefixCache::default()]);
        plain.prefixes = Box::new([]);
        cached.prefill_chunk = Some(PrefillChunk::Tokens512);
        plain.prefill_chunk = cached.prefill_chunk;
        let mut check = |ids: &[u32], budget, skipped| {
            check_prefix(&mut cached, &mut plain, ids, budget, skipped)
        };

        let mut ids = vec![1; 1540];
        check(&ids, 40, 0);
        check(&ids, 40, 4);
        ids[1539] = 7; // Only the last token changes.
        check(&ids, 40, 4);
        ids[1536] = 2;
        check(&ids, 40, 3);
        ids[600] = 3;
        check(&ids, 40, 1);
        ids[0] = 4;
        check(&ids, 40, 0);
        // A shrink to an exact boundary must forget the old tail before regrowth.
        check(&ids[..1537], 40, 3);
        check(&ids, 40, 3);
        check(&ids[..1520], 40, 2);
        check(&ids, 40, 2);
        // Grow through 2,048, then shrink with a change in the third chunk.
        check(&ids, 300, 4);
        check(&ids, 600, 4);
        ids[1100] = 5;
        check(&ids, 300, 2);
        check(&ids, 40, 4);
        ids[0] = 6;
        check(&ids, 300, 0);
        check(&ids[..1025], 40, 2);
        check(&ids, 40, 2);

        // At row 512 a one-row tail takes the compiled path. Its mask width
        // changes with the budget, and a two-row tail uses a different graph.
        check(&ids[..514], 40, 1);
        check(&ids[..514], 40, 2);
        check(&ids[..514], 300, 1);
        check(&ids[..514], 300, 2);
        check(&ids[..515], 300, 1);
        check(&ids[..514], 300, 1);
        check(&ids[..513], 300, 1);
        check(&ids[..514], 300, 1);

        check(&[1, 7, 3], 4, 0);
        check(&[1, 7, 5], 4, 1);
        check(&[1, 7, 3], 4, 1);
        check(&[2, 7, 3], 4, 0);
        check(&[2, 7, 3], 300, 1);
        check(&[2, 7, 8], 300, 1);
        check(&[2, 7, 8, 3], 4, 0);
        check(&[2], 4, 0);
        check(&[2, 7, 8, 3], 4, 0);
        check(&[2, 7], 4, 0);
        check(&[2, 7], 300, 1);
        cached.reset();
        assert!(cached.prefill(LlmInput::text(&[2, 7, 16])).is_err());
        assert_eq!(cached.position(), 0);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn capacity_growth_and_shrink_preserve_reset_outputs() {
        let mut model = tiny(Variant::Bf16Compiled);
        model.prepare(3, 1).unwrap();
        let output = model.prefill(LlmInput::text(&[1, 7, 3])).unwrap();
        let expected = values(&model, &output);
        model.reset();
        model.prepare(3, 4096).unwrap();
        let traces = model.backend.stream().counters().trace_callbacks;
        model.prefill(LlmInput::text(&[1, 7, 3])).unwrap();
        model.forward(&[2], 3).unwrap();
        assert_eq!(model.backend.stream().counters().trace_callbacks, traces);
        model.reset();
        model.prepare(5119, 128).unwrap();
        assert_eq!(model.capacity(), 5376);
        let long = vec![7; 5119];
        let output = model.prefill(LlmInput::text(&long)).unwrap();
        assert_eq!(output.shape().dims(), &[1, 16]);
        assert_eq!(model.position(), 5119);
        let traces = model.backend.stream().counters().trace_callbacks;
        model.forward(&[2], 5119).unwrap();
        model.forward(&[3], 5120).unwrap();
        assert_eq!(model.backend.stream().counters().trace_callbacks, traces);
        model.reset();
        model.prepare(3, 1).unwrap();
        assert_eq!(model.capacity(), 256);
        let output = model.prefill(LlmInput::text(&[1, 7, 3])).unwrap();
        assert_eq!(values(&model, &output), expected);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn prepared_state_changed_inputs_and_retained_outputs() {
        let mut model = tiny(Variant::Bf16Compiled);
        model.prepare(3, 4).unwrap();
        let status = model.preparation_status();
        assert_eq!(status.state, TextPreparationState::Ready);
        assert_eq!(status.prepared_sequence_lengths, vec![1, 2, 3]);
        assert_eq!(
            status.compiled_scopes,
            vec![
                TextCompilationScope::LocalSubgraphs,
                TextCompilationScope::DecoderBlock
            ]
        );
        assert_eq!(status.kv_capacity, Some(model.capacity()));
        let first = model.forward(&[1, 2, 3], 0).unwrap();
        assert_eq!(first.shape().dims(), &[3, 16]);
        let retained = values(&model, &first);
        let next = model.forward(&[4], 3).unwrap();
        let expected_next = values(&model, &next);
        assert_eq!(model.position(), 4);
        assert!(model.forward(&[5], 0).is_err());
        assert_eq!(model.position(), 4);
        model.reset();
        let repeated = model.forward(&[1, 2, 3], 0).unwrap();
        assert_eq!(values(&model, &repeated), retained);
        let next_again = model.forward(&[4], 3).unwrap();
        assert_eq!(values(&model, &next_again), expected_next);
        model.reset();
        let changed = model.forward(&[3, 2, 1], 0).unwrap();
        assert_ne!(values(&model, &changed), retained);
        assert_eq!(values(&model, &first), retained);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn prefill_schedule_matches_explicit_cache_prefix_and_final_token() {
        let mut model = tiny(Variant::Bf16Compiled);
        model.prepare(3, 4).unwrap();
        let output = model.prefill(LlmInput::text(&[1, 7, 3])).unwrap();
        assert_eq!(model.position(), 3);
        assert_eq!(output.shape().dims(), &[1, 16]);
        let expected = values(&model, &output);
        model.reset();
        // A full forward keeps its [length,vocab] contract. Evaluating the
        // discarded prefix head cannot alter functional explicit KV state.
        let prefix = model.forward(&[1, 7], 0).unwrap();
        assert_eq!(prefix.shape().dims(), &[2, 16]);
        let last = model.forward(&[3], 2).unwrap();
        assert_eq!(values(&model, &last), expected);
        model.reset();
        assert!(model.prepare(MAX_CONTEXT + 1, 0).is_err());
        let invalid = model.preparation_status();
        assert_eq!(invalid.state, TextPreparationState::Invalidated);
        assert!(invalid.compiled_scopes.is_empty());
        assert!(invalid.prepared_sequence_lengths.is_empty());
        assert!(model.forward(&[1], 0).is_err());
        model.reset();
        assert_eq!(
            model.preparation_status().state,
            TextPreparationState::Unprepared
        );
        model.prepare(3, 4).unwrap();
        assert_eq!(
            model.preparation_status().state,
            TextPreparationState::Ready
        );
        let repeated = model.prefill(LlmInput::text(&[1, 7, 3])).unwrap();
        assert_eq!(values(&model, &repeated), expected);
    }

    #[test]
    #[ignore = "requires exclusive Apple Silicon Metal test slot and pinned MLX SDK"]
    fn public_and_compiled_reference_trajectory_agree() {
        let mut public = tiny(Variant::Bf16Public);
        let mut compiled = tiny(Variant::Bf16Compiled);
        public.prepare(3, 8).unwrap();
        compiled.prepare(3, 8).unwrap();
        let p = public.forward(&[1, 7, 3], 0).unwrap();
        let c = compiled.forward(&[1, 7, 3], 0).unwrap();
        // BF16 rounding and SDPA tiling can differ at the last bit. This checks
        // complete finite logits and per-row greedy parity, not bitwise kernels.
        let check = |p: &Tensor, c: &Tensor| {
            let a = values(&public, p);
            let b = values(&compiled, c);
            assert_eq!(a.len(), b.len());
            for (&x, &y) in a.iter().zip(&b) {
                assert!(
                    x.is_finite() && y.is_finite() && (x - y).abs() <= 0.05 + 0.03 * x.abs(),
                    "{x} != {y}"
                );
            }
            for (a, b) in a.chunks(16).zip(b.chunks(16)) {
                let argmax = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                };
                assert_eq!(argmax(a), argmax(b));
            }
        };
        check(&p, &c);
        // Both sides consume this same input trajectory.
        for (position, token) in [(3, 4), (4, 9), (5, 2)] {
            let p = public.forward(&[token], position).unwrap();
            let c = compiled.forward(&[token], position).unwrap();
            // Each pair is checked after actual evaluation, including new KV.
            let a = values(&public, &p);
            let b = values(&compiled, &c);
            for (&x, &y) in a.iter().zip(&b) {
                assert!(x.is_finite() && y.is_finite() && (x - y).abs() <= 0.05 + 0.03 * x.abs());
            }
        }
    }
}
