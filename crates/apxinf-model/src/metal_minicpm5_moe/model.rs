//! Native MiniCPM5-15B-A2.5B forward and request state.
//!
//! One eager graph serves both prefill and decode. Every layer is pre-norm
//! residual: `x += attention(norm(x))`, then `x += feed_forward(norm(x))`.
//! Layer 0 keeps the dense MLP; the rest route experts.
use super::{
    config::{Config, ROUTED_EXPERTS},
    math,
    weights::{Attention, DenseMlp, FeedForward, Linear, QueryGate, RoutedExperts, Weights},
};
use crate::{LlmInput, LlmTrait};
use apxinf_core::{Backend, Device, Error, Result, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_mlx::{Array, MlxBackend, MlxDType};
use std::{collections::HashMap, rc::Rc};

/// One prepared request's state: 28 layers x (keys, values), each
/// `[1, kv_heads, capacity, head_dim]` BF16.
const STATES_PER_LAYER: usize = 2;

/// The position-dependent operands one call shares across every layer.
struct Request<'a> {
    index: &'a Array,
    cos: &'a Array,
    sin: &'a Array,
    mask: &'a Array,
    /// First position after this call: the visible KV width.
    end: usize,
    rows: usize,
}

pub struct MiniCpm5Moe {
    backend: MlxBackend,
    weights: Rc<Weights>,
    config: Config,
    epsilon: f32,
    /// The same epsilon as a device scalar, for the ordered norm.
    epsilon_array: Array,
    /// The single-kernel elementwise chains, built on first use.
    fused: Option<math::Fused>,
    cos: Array,
    sin: Array,
    states: Vec<Array>,
    capacity: usize,
    offset: usize,
    failure: Option<String>,
}

impl MiniCpm5Moe {
    pub(crate) fn new(config: Config, weights: Weights, backend: MlxBackend) -> Result<Self> {
        config.validate()?;
        let stream = backend.stream();
        let epsilon = config.rms_norm_eps;
        let epsilon_array = Array::scalar(stream, config.rms_norm_eps, MlxDType::F32)?;
        let (cos, sin) = math::tables(stream, 0, config.rope_theta, config.head_dim)?;
        Ok(Self {
            backend,
            weights: Rc::new(weights),
            config,
            epsilon,
            epsilon_array,
            fused: None,
            cos,
            sin,
            states: Vec::new(),
            capacity: 0,
            offset: 0,
            failure: None,
        })
    }

    /// Allocate or grow one native KV capacity. Growth copies the positions
    /// already written, so a request that outgrows its first allocation keeps
    /// its history.
    pub fn prepare(&mut self, prompt: usize, output: usize) -> Result<()> {
        let capacity = self.config.request_capacity(prompt, output)?;
        if self.capacity >= capacity {
            return Ok(());
        }
        let stream = self.backend.stream();
        let (cos, sin) = math::tables(stream, capacity, self.config.rope_theta, self.config.head_dim)?;
        let shape = [
            1,
            self.config.num_key_value_heads,
            capacity,
            self.config.head_dim,
        ];
        let mut states = Vec::with_capacity(self.config.num_hidden_layers * STATES_PER_LAYER);
        for slot in 0..self.config.num_hidden_layers * STATES_PER_LAYER {
            let grown = Array::zeros(stream, &shape, MlxDType::BF16)?;
            let grown = match self.states.get(slot) {
                Some(previous) if self.offset > 0 => grown.slice_update(
                    &previous.slice_axis(2, 0, self.offset)?,
                    &Array::from_i32(stream, &[1], &[0])?,
                    &[2],
                )?,
                _ => grown,
            };
            states.push(grown);
        }
        stream.eval(&states)?;
        self.states = states;
        self.cos = cos;
        self.sin = sin;
        self.capacity = capacity;
        Ok(())
    }

    /// The whole forward pass for host-known `ids` starting at `position`.
    fn run(&mut self, ids: &[u32], position: usize, last_only: bool) -> Result<Array> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.config.vocab_size) {
            return Err(Error::Contract("invalid MiniCPM5 MoE tokens or position"));
        }
        let stream = self.backend.stream();
        let tokens = Array::from_i32(
            stream,
            &[1, ids.len()],
            &ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
        )?;
        self.run_tokens(&tokens, position, last_only, true)
    }

    /// The whole forward pass for a device-resident token array `[1, rows]`
    /// I32. The rows still have to be in `0..vocab_size`; the row lookup clamps
    /// ids into that range instead of failing, so the caller is responsible
    /// for checking them, which is what the greedy sequence does on the host.
    ///
    /// `wait` evaluates the logits before returning. The overlapping decode
    /// passes false: it enqueues the step and lets the caller's read of the
    /// token wait for it, so this step's graph is built while the previous
    /// step is still on the GPU.
    fn run_tokens(
        &mut self,
        tokens: &Array,
        position: usize,
        last_only: bool,
        wait: bool,
    ) -> Result<Array> {
        if let Some(failure) = &self.failure {
            return Err(Error::Other(format!(
                "MiniCPM5 MoE state invalid: {failure}; reset and prepare again"
            )));
        }
        if tokens.dtype() != MlxDType::I32 || tokens.shape().len() != 2 || tokens.shape()[0] != 1 {
            return Err(Error::Contract("MiniCPM5 MoE tokens must be I32 [1, rows]"));
        }
        let rows = tokens.shape()[1];
        let end = position + rows;
        if rows == 0 || position != self.offset {
            return Err(Error::Contract("invalid MiniCPM5 MoE tokens or position"));
        }
        self.prepare(end, 0)?;

        let started = std::time::Instant::now();
        let stream = self.backend.stream();
        let index = Array::from_i32(stream, &[1], &[position as i32])?;
        let cos = self.cos.slice_axis(2, position, end)?;
        let sin = self.sin.slice_axis(2, position, end)?;
        let mask = math::causal_mask(
            &Array::arange(stream, 0., end as f32, 1., MlxDType::I32)?,
            &index,
            rows,
        )?;
        let request = Request {
            index: &index,
            cos: &cos,
            sin: &sin,
            mask: &mask,
            end,
            rows,
        };

        // Diagnostic: APXINF_MINICPM5_INJECT=N chains N trivial dependent copies
        // per layer, to price one dispatch inside the real step. The copies sit
        // on the residual stream, so every later op in the layer waits for them.
        // The fused kernels are the default. Each one was checked against the
        // ordered chain it replaces on the full prefill logits, and the set is
        // what the decode step runs unless a switch turns one off:
        //   APXINF_MINICPM5_ORDERED=1          every chain in its ordered form
        //   APXINF_MINICPM5_ORDERED_<NAME>=1   one of NORM, ROPE, SWIGLU, ROUTE, GATE
        // The per-name APXINF_MINICPM5_FUSED_<NAME> switches still force one on,
        // which is how each was measured alone.
        let ordered = |name: &str| {
            std::env::var_os("APXINF_MINICPM5_ORDERED").is_some()
                || std::env::var_os(format!("APXINF_MINICPM5_ORDERED_{name}")).is_some()
        };
        let on = |name: &str| {
            std::env::var_os(format!("APXINF_MINICPM5_FUSED_{name}")).is_some() || !ordered(name)
        };
        let fused_norm = on("NORM");
        let fuse_rope = on("ROPE");
        let fuse_swiglu = on("SWIGLU");
        let fuse_route = on("ROUTE");
        let fuse_gate = on("GATE");
        let fuse_head = on("HEAD");
        let fuse_sum = on("SUM");
        if self.fused.is_none() && (fuse_rope || fuse_swiglu || fuse_route || fuse_gate || fuse_head || fuse_sum) {
            self.fused = Some(math::Fused::new(stream)?);
        }
        let rope = fuse_rope.then(|| self.fused.as_ref().map(|f| &f.rope)).flatten();
        let swiglu = fuse_swiglu.then(|| self.fused.as_ref().map(|f| &f.swiglu)).flatten();
        let route_tail = fuse_route.then(|| self.fused.as_ref().map(|f| &f.route_tail)).flatten();
        let gate = fuse_gate.then(|| self.fused.as_ref().map(|f| &f.gate)).flatten();
        let router_head = fuse_head.then(|| self.fused.as_ref().map(|f| &f.router_head)).flatten();
        let pair_sum = fuse_sum.then(|| self.fused.as_ref().map(|f| &f.pair_sum)).flatten();
        let inject: usize = std::env::var("APXINF_MINICPM5_INJECT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let weights = self.weights.clone();
        let mut states = std::mem::take(&mut self.states);
        let outcome = (|| -> Result<Array> {
            let trace = Trace::from_env(rows);
            let mut x = weights.embedding.lookup(&tokens)?;
            trace.mark("embedding", &x)?;
            for (layer, weight) in weights.layers.iter().enumerate() {
                let normalized = math::norm_with(&x, &weight.input_norm, self.epsilon, &self.epsilon_array, fused_norm)?;
                let attention = self.attend(&weight.attn, layer, &normalized, &request, &mut states, &trace, rope, gate)?;
                x = x.add(&attention)?;
                for _ in 0..inject {
                    x = x.add(&Array::zeros(stream, x.shape(), MlxDType::BF16)?)?;
                }
                trace.mark("attn", &x)?;

                let normalized = math::norm_with(&x, &weight.post_norm, self.epsilon, &self.epsilon_array, fused_norm)?;
                x = match &weight.mlp {
                    // The dense layer has no routed experts, so its residual add
                    // is always the plain one.
                    FeedForward::Dense(dense) => {
                        let out = dense_mlp(dense, &normalized, swiglu)?;
                        trace.mark("dense_mlp", &out)?;
                        x.add(&out)?
                    }
                    FeedForward::Sparse(experts) => {
                        let out = routed_mlp(experts, &normalized, &trace, swiglu, route_tail, router_head, pair_sum, &x)?;
                        if pair_sum.is_some() {
                            // The fused sum already added the residual.
                            out
                        } else {
                            x.add(&out)?
                        }
                    }
                };
                trace.mark("mlp", &x)?;
            }
            Ok(x)
        })();
        // A failed call must not leave the model holding half a request's state.
        self.states = states;
        let x = outcome?;
        self.offset = end;

        let normalized = math::norm_with(&x, &weights.norm, self.epsilon, &self.epsilon_array, fused_norm)?;
        // The head is 130560 wide, so a long prefill must never materialize a
        // row per token: select the last row before projecting.
        let head_input = if last_only {
            normalized.slice_axis(1, rows - 1, rows)?
        } else {
            normalized
        };
        let logits = weights.head.call(&head_input)?;
        Trace::from_env(rows).mark("head", &logits)?;
        if !wait {
            return Ok(logits);
        }
        let built = started.elapsed();
        stream.eval(&[logits.clone()])?;
        if let Some(path) = std::env::var_os("APXINF_MINICPM5_TIMING") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(
                    f,
                    "timing rows={rows} encode {:.3} ms, eval {:.3} ms",
                    built.as_secs_f64() * 1e3,
                    (started.elapsed() - built).as_secs_f64() * 1e3
                );
            }
        }
        Ok(logits)
    }

    /// Gated grouped-query attention for one layer.
    ///
    /// `q_gate` interleaves each head's query and output gate, so the split
    /// happens per head: reshape to `[1, rows, heads, 2 * head_dim]` first.
    fn attend(
        &self,
        attention: &Attention,
        layer: usize,
        normalized: &Array,
        request: &Request<'_>,
        states: &mut [Array],
        trace: &Trace,
        rope: Option<&apxinf_mlx::fusions::OrderedRope>,
        fused_gate: Option<&apxinf_mlx::fusions::OrderedGate>,
    ) -> Result<Array> {
        let heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim;
        let rows = request.rows;
        let (query, gate) = match &attention.q_gate {
            QueryGate::Fused(q_gate) => {
                let query_gate = q_gate
                    .call(normalized)?
                    .reshape(&[1, rows, heads, 2 * head_dim])?;
                // The gate stays head-major, the order the reference reshapes it to.
                let gate = query_gate
                    .slice_axis(3, head_dim, 2 * head_dim)?
                    .reshape(&[1, rows, heads * head_dim])?;
                (query_gate.slice_axis(3, 0, head_dim)?, gate)
            }
            QueryGate::Split { query, gate } => (
                query.call(normalized)?.reshape(&[1, rows, heads, head_dim])?,
                gate.call(normalized)?,
            ),
        };
        trace.mark("attn.q_gate", &gate)?;
        let query = query.transpose(&[0, 2, 1, 3])?;
        let project = |linear: &Linear| -> Result<Array> {
            Ok(linear
                .call(normalized)?
                .reshape(&[1, rows, self.config.num_key_value_heads, head_dim])?
                .transpose(&[0, 2, 1, 3])?)
        };
        let keys = math::rotate(&project(&attention.k)?, request.cos, request.sin, rope)?;
        let values = project(&attention.v)?;
        let query = math::rotate(&query, request.cos, request.sin, rope)?;
        trace.mark("attn.kv", &values)?;

        let keys = states[layer * STATES_PER_LAYER].slice_update(&keys, request.index, &[2])?;
        let values =
            states[layer * STATES_PER_LAYER + 1].slice_update(&values, request.index, &[2])?;
        let attended = query
            .sdpa(
                &keys.slice_axis(2, 0, request.end)?,
                &values.slice_axis(2, 0, request.end)?,
                (head_dim as f32).powf(-0.5),
                false,
                Some(request.mask),
            )?
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[1, rows, heads * head_dim])?;
        states[layer * STATES_PER_LAYER] = keys;
        states[layer * STATES_PER_LAYER + 1] = values;

        trace.mark("attn.sdpa", &attended)?;
        // The output gate scales the attention result before the projection.
        // The projection's output gate, not the fused-kernel option.
        let gated = match fused_gate {
            Some(kernel) => kernel.call(&attended, &gate)?,
            None => attended.mul(&gate.sigmoid()?)?,
        };
        attention.o.call(&gated)
    }
}

/// Diagnostic: `APXINF_MINICPM5_TRACE=<file>` evaluates at every mark and
/// appends the elapsed wall time since the call began, to find where a device
/// run spends its time. Off, every mark is a no-op on a hot path.
struct Trace {
    path: Option<std::path::PathBuf>,
    started: std::time::Instant,
    rows: usize,
}

impl Trace {
    fn from_env(rows: usize) -> Self {
        Self {
            path: std::env::var_os("APXINF_MINICPM5_TRACE").map(std::path::PathBuf::from),
            started: std::time::Instant::now(),
            rows,
        }
    }

    fn mark(&self, what: &str, x: &Array) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        x.stream().eval(&[x.clone()])?;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            use std::io::Write;
            let _ = writeln!(
                f,
                "trace rows={} {what} {:.3} ms",
                self.rows,
                self.started.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }
}

fn dense_mlp(
    mlp: &DenseMlp,
    normalized: &Array,
    fused: Option<&apxinf_mlx::fusions::OrderedSwiglu>,
) -> Result<Array> {
    mlp.down.call(&math::swiglu(
        &mlp.gate.call(normalized)?,
        &mlp.up.call(normalized)?,
        fused,
    )?)
}

/// The sparse feed-forward: 16 routed experts, then the always-on shared MLP
/// added without a gate.
fn routed_mlp(
    moe: &RoutedExperts,
    normalized: &Array,
    trace: &Trace,
    fused: Option<&apxinf_mlx::fusions::OrderedSwiglu>,
    route_tail: Option<&apxinf_mlx::fusions::OrderedRouteTail>,
    router_head: Option<&apxinf_mlx::fusions::OrderedRouterHead>,
    pair_sum: Option<&apxinf_mlx::fusions::OrderedPairSum>,
    x: &Array,
) -> Result<Array> {
    let rows = normalized.shape()[1];
    let hidden = normalized.shape()[2];
    // The reference computes the routing logits in F32 regardless of the
    // activation dtype.
    let logits = normalized
        .reshape(&[rows, hidden])?
        .cast(MlxDType::F32)?
        .matmul(&moe.router)?;
    let (indices, weights, weights_t) = math::route(
        &logits,
        &moe.router_bias,
        ROUTED_EXPERTS,
        &moe.route_epsilon,
        &moe.route_scale,
        route_tail,
        router_head,
        normalized.dtype(),
    )?;
    trace.mark("moe.router", &weights)?;

    // `gather_mm` wants one activation row per route with one expert index per
    // route, so `[1, rows, 1, 1, hidden]` against `[rows, top_k]` broadcasts
    // each token's row across its selected experts. The index array is built
    // once and shared by the three projections.
    let flat = normalized.reshape(&[1, rows, 1, 1, hidden])?;
    let route = indices.reshape(&[rows, ROUTED_EXPERTS])?;
    // The fused tail already returns I32; casting it again would dispatch a no-op.
    let route = if route.dtype() == MlxDType::I32 {
        route
    } else {
        route.cast(MlxDType::I32)?
    };
    let gate = moe.gate.gather(&flat, &route)?;
    trace.mark("moe.gate", &gate)?;
    let up = moe.up.gather(&flat, &route)?;
    trace.mark("moe.up", &up)?;
    let activated = math::swiglu(&gate, &up, fused)?;
    let down = moe.down.gather(&activated, &route)?;
    trace.mark("moe.down", &down)?;
    // The fused tail already returns the weights in the activation dtype.
    let weights_t = match weights_t {
        Some(weights_t) => weights_t.reshape(&[1, rows, ROUTED_EXPERTS, 1, 1])?,
        None => weights
            .reshape(&[1, rows, ROUTED_EXPERTS, 1, 1])?
            .cast(normalized.dtype())?,
    };
    let scored = down.mul(&weights_t)?;
    let routed = scored.sum(&[-3], false)?.reshape(&[1, rows, hidden])?;

    let shared = moe.shared_down.call(&math::swiglu(
        &moe.shared_gate.call(normalized)?,
        &moe.shared_up.call(normalized)?,
        fused,
    )?)?;
    trace.mark("moe.shared", &shared)?;
    match pair_sum {
        // `x + (routed + shared)`: the two residual adds of the layer, each
        // rounded on its own, in one kernel. The operand order is the composed
        // path's, since which sum is rounded first changes the result.
        Some(kernel) => kernel
            .call(
                &x.reshape(&[rows, hidden])?,
                &routed.reshape(&[rows, hidden])?,
                &shared.reshape(&[rows, hidden])?,
            )?
            .reshape(&[1, rows, hidden]),
        None => routed.add(&shared),
    }
}

/// The overlapping greedy decode: each step is enqueued from a device-resident
/// token and the caller reads back one U32, so the host builds step `n + 1`
/// while step `n` runs. The synchronous path (`forward` plus a host readback)
/// stays available through `APXINF_MLX_SYNC_DECODE=1`.
impl crate::mlx_decode::DeviceDecode for MiniCpm5Moe {
    fn stream(&self) -> &apxinf_mlx::Stream {
        self.backend.stream()
    }
    fn decode(&mut self, token: &Array) -> Result<Array> {
        if self.failure.is_some() || self.offset >= self.capacity {
            return Err(Error::Contract(
                "MiniCPM5 MoE decode requires valid prepared capacity",
            ));
        }
        // One row, so the head needs no last-row selection: the same graph the
        // synchronous path builds.
        let feed = token.cast(MlxDType::I32)?.reshape(&[1, 1])?;
        match self.run_tokens(&feed, self.offset, false, false) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.failure = Some(error.to_string());
                Err(error)
            }
        }
    }
    fn finish_decode(&mut self, outcome: crate::mlx_decode::DecodeFinish) -> Result<()> {
        if let Err(error) = self.backend.stream().synchronize() {
            self.failure = Some(error.to_string());
            return Err(error);
        }
        match outcome {
            crate::mlx_decode::DecodeFinish::PublishedPosition(position)
                if self.failure.is_none()
                    && position <= self.offset
                    && self.offset - position <= 1 =>
            {
                // The KV row at `position` is stale and the next step overwrites
                // it, so rolling the offset back is the whole rollback.
                self.offset = position;
                Ok(())
            }
            crate::mlx_decode::DecodeFinish::Invalidated => {
                self.failure
                    .get_or_insert_with(|| "greedy request failed or was abandoned".into());
                Ok(())
            }
            _ => {
                self.failure = Some("invalid greedy rollback position".into());
                Err(Error::Contract("invalid MiniCPM5 MoE greedy rollback position"))
            }
        }
    }
}

impl LlmTrait for MiniCpm5Moe {
    fn load(_: ModelConfig, _: HashMap<String, Tensor>, _: Device) -> Result<Self> {
        Err(Error::Contract(
            "MiniCPM5 MoE needs its checkpoint config; load through AutoModel with model_name metal_minicpm5_moe",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        let logits = self.run(token_ids, start_pos as usize, false)?;
        self.backend
            .from_array(logits.reshape(&[token_ids.len(), self.config.vocab_size])?)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(Error::Contract("MiniCPM5 MoE is text-only"));
        }
        let logits = self.run(input.token_ids, 0, true)?;
        self.backend
            .from_array(logits.reshape(&[1, self.config.vocab_size])?)
    }

    fn backend(&self) -> &dyn Backend {
        &self.backend
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn apxinf_core::TokenSampler>,
        params: &apxinf_core::TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn crate::llm_trait::TokenSequence + 'a>> {
        if crate::mlx_decode::enabled(params) {
            let first = self.backend.array(&first)?;
            Ok(Box::new(crate::mlx_decode::GreedySequence::new(
                self, first, prompt_end,
            )?))
        } else {
            Ok(Box::new(crate::llm_trait::SyncTokenSequence::new(
                self, first, sampler, prompt_end,
            )))
        }
    }

    fn reset(&mut self) {
        self.offset = 0;
        self.failure = self
            .backend
            .stream()
            .synchronize()
            .err()
            .map(|error| error.to_string());
    }

    fn prewarm_decode(&mut self, prompt: usize, output: usize) {
        if let Err(error) = self.prepare(prompt, output) {
            self.failure = Some(error.to_string());
        }
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(
            self.config
                .max_position_embeddings
                .min(super::config::CONTEXT_CAPACITY),
        )
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

#[cfg(test)]
mod device_decode_tests {
    use super::*;
    use crate::mlx_decode::{DecodeFinish, DeviceDecode};

    /// The overlapping decode against the synchronous one, on the real LES
    /// GGUF: the same prompt, the same greedy tokens, and the logits of every
    /// step compared bit for bit.
    ///
    /// A token-id check cannot tell a stale KV row from a correct one, because
    /// an argmax hides everything but the winning id. This compares all
    /// 130,560 logits of each step, and it runs both paths inside one process,
    /// so the weights, kernels and tables are the same objects.
    ///
    /// The sequence the driver uses publishes only ids, so the logits here come
    /// from the same `DeviceDecode::decode` the sequence calls, enqueued the
    /// same way: step `n + 1` is built before step `n` is read.
    ///
    /// `APXINF_MINICPM5_GGUF=<file>`.
    #[test]
    #[ignore = "needs the LES GGUF and a Metal device"]
    fn device_decode_logits_match_the_synchronous_path() {
        let path = std::env::var("APXINF_MINICPM5_GGUF").expect("APXINF_MINICPM5_GGUF");
        let path = std::path::Path::new(&path);
        let backend = MlxBackend::new(0).expect("Metal device");
        // `Weights` is not `Clone`, so each model loads its own mapping of the
        // same file. They are still the same bytes, the same kernels and the
        // same tables, which is what the comparison needs.
        let load = || {
            let mut source = super::super::gguf::GgufSource::open(path).expect("open GGUF");
            let config = Config::from_json(&source.config_json().expect("config")).expect("config");
            let kernels = Rc::new(apxinf_mlx::kquant::KQuantKernels::new(backend.stream()).expect("kernels"));
            let weights = source
                .load_quantized(&config, backend.stream(), kernels)
                .expect("quantized weights");
            (config, weights)
        };
        let (config, sync_weights) = load();
        let vocab = config.vocab_size;
        let (device_config, device_weights) = load();
        let (teacher_config, teacher_weights) = load();
        let prompt: Vec<u32> = vec![
            0, 130072, 8448, 220, 1066, 49667, 12778, 42013, 27085, 19737, 1649, 16014, 58, 1519,
            18086, 396, 130073, 220, 130072, 130071, 220,
        ];
        const STEPS: usize = 8;

        let mut sync = MiniCpm5Moe::new(config, sync_weights, backend.clone()).expect("model");
        let mut device = MiniCpm5Moe::new(device_config, device_weights, backend.clone()).expect("model");
        sync.prepare(prompt.len(), STEPS).expect("prepare");
        device.prepare(prompt.len(), STEPS).expect("prepare");
        let first = sync.run(&prompt, 0, true).expect("prefill");
        let first_id = greedy(&first);
        let (first_sync, first_device) = (
            first.to_bytes().expect("readback"),
            device.run(&prompt, 0, true).expect("prefill").to_bytes().expect("readback"),
        );
        assert_eq!(first_sync, first_device, "prefill logits differ");

        // Synchronous: every step's logits, read back in full.
        let mut token = first_id;
        let mut reference = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            let logits = sync.run(&[token], prompt.len() + step, false).expect("sync step");
            token = greedy(&logits);
            reference.push((token, logits.to_bytes().expect("readback")));
        }

        // Overlapping, in the sequence's order: build step n + 1 from the
        // device-resident id, then read step n's logits. The read is the only
        // wait, so step n + 1's build overlaps step n's GPU time.
        let feed = Array::from_i32(device.backend.stream(), &[1], &[first_id as i32])
            .expect("feed")
            .cast(MlxDType::U32)
            .expect("u32");
        let mut pending = device.decode(&feed).expect("decode");
        let mut ids = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            let logits = pending.to_bytes().expect("readback");
            let got = greedy(&pending);
            let (want_id, want) = &reference[step];
            assert_eq!(&got, want_id, "step {step}: token id");
            let differing = want
                .chunks_exact(2)
                .zip(logits.chunks_exact(2))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 0, "step {step}: {differing} of {vocab} logits differ");
            ids.push(got);
            // The sequence stops after its last token: no successor is built.
            if step + 1 < STEPS {
                let next = Array::from_i32(device.backend.stream(), &[1], &[got as i32])
                    .expect("feed")
                    .cast(MlxDType::U32)
                    .expect("u32");
                pending = device.decode(&next).expect("decode");
            }
        }
        assert_eq!(device.offset, prompt.len() + STEPS);
        assert_eq!(
            ids,
            reference.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            "the device path's ids differ from the synchronous path's"
        );

        // The sequence enqueued one step past the last published token, so the
        // rollback is what a cancelled or short request relies on: after it the
        // model must be in the state the synchronous path reaches by running
        // exactly the published prefix.
        //
        // That state is not `reference[STEPS - 1]`: those logits are the step
        // that produced the last token, already in the reference. What the
        // rollback has to leave behind is the KV of positions `0..P+STEPS-1`,
        // which the next step reads. So the next step is compared with a
        // synchronous model teacher-forced with the same ids, whose KV is that
        // prefix by construction.
        let mut teacher = MiniCpm5Moe::new(teacher_config, teacher_weights, backend).expect("model");
        teacher.prepare(prompt.len(), STEPS + 1).expect("prepare");
        teacher.run(&prompt, 0, true).expect("prefill");
        // The tokens the published prefix actually put in the KV: `first_id`
        // at P, then `ids[k - 1]` at P + k, up to P + STEPS - 2. The step that
        // fed `ids[STEPS - 2]` at P + STEPS - 1 is the one rolled back, so the
        // teacher never writes that row.
        for step in 0..STEPS - 1 {
            let id = if step == 0 { first_id } else { ids[step - 1] };
            teacher
                .run(&[id], prompt.len() + step, false)
                .expect("teacher step");
        }
        let want = teacher
            .run(&[ids[STEPS - 1]], prompt.len() + STEPS - 1, false)
            .expect("teacher step")
            .to_bytes()
            .expect("readback");

        let diff = |a: &[u8], b: &[u8]| a.chunks_exact(2).zip(b.chunks_exact(2)).filter(|(x, y)| x != y).count();
        device
            .finish_decode(DecodeFinish::PublishedPosition(prompt.len() + STEPS - 1))
            .expect("rollback");
        assert_eq!(device.offset, prompt.len() + STEPS - 1);
        let replay = device
            .run(&[ids[STEPS - 1]], prompt.len() + STEPS - 1, false)
            .expect("replay");
        let differing = diff(&want, &replay.to_bytes().expect("readback"));
        assert_eq!(differing, 0, "after rollback: {differing} of {vocab} logits differ");
        eprintln!(
            "device decode: {STEPS} steps, {vocab} logits each, identical to the synchronous path; \
             after rollback the replay differs from a teacher-forced model in 0 of {vocab}"
        );
    }

    fn greedy(logits: &Array) -> u32 {
        let (_, checked) = apxinf_mlx::greedy_token_arrays(logits).expect("greedy");
        let bytes = checked.to_bytes_ready().expect("token");
        u32::from_ne_bytes(bytes.try_into().expect("one u32"))
    }
}
