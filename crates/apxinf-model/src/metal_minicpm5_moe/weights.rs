//! Host mapping and device upload for MiniCPM5-15B-A2.5B.
//!
//! Every text tensor is BF16 except the routing correction bias, which is F32.
//! The router projection is stored BF16 in the checkpoint but kept F32 at run
//! time, because the reference computes the routing logits and their softmax in
//! FP32 before selecting experts.
//!
//! Linear operands are held as canonical `[in, out]` matrices, so a forward
//! pass is a plain matmul with no per-call transpose. Routed experts are stacked
//! per layer as `[experts, in, out]`, the layout MLX `gather_mm` expects for a
//! per-row gather.
use super::config::Config;
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_mlx::kquant::{KQuantKernels, QExperts, QMatrix};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::{collections::HashMap, rc::Rc};

/// Where checkpoint tensors come from, by Hugging Face name: the safetensors
/// map, or a GGUF read on demand.
pub(crate) trait Source {
    fn take(&mut self, name: &str) -> Result<Option<Tensor>>;
    /// Source tensors that were never taken, sorted.
    fn leftovers(&self) -> Vec<String>;
}

impl Source for HashMap<String, Tensor> {
    fn take(&mut self, name: &str) -> Result<Option<Tensor>> {
        Ok(self.remove(name))
    }
    fn leftovers(&self) -> Vec<String> {
        let mut extra: Vec<_> = self.keys().cloned().collect();
        extra.sort();
        extra
    }
}

impl Source for super::gguf::GgufSource {
    fn take(&mut self, name: &str) -> Result<Option<Tensor>> {
        super::gguf::GgufSource::take(self, name)
    }
    fn leftovers(&self) -> Vec<String> {
        super::gguf::GgufSource::leftovers(self)
    }
}

/// One projection: dense BF16 as canonical `[in, out]`, or the GGUF's raw
/// K-quant rows `[out, in]` computed in place by the K-quant kernels.
#[derive(Clone)]
pub(crate) enum Linear {
    Dense { weight: Array },
    Quant { weight: QMatrix, kernels: Rc<KQuantKernels> },
}

impl Linear {
    pub fn call(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => x.matmul(weight),
            Self::Quant { weight, kernels } => kernels.matmul(weight, x),
        }
    }
}

/// Every routed expert of one projection: dense BF16 stacked `[experts, in,
/// out]`, or the GGUF's expert-major packed K-quant blob.
#[derive(Clone)]
pub(crate) enum ExpertProjection {
    Dense { weight: Array },
    Quant { weight: QExperts, kernels: Rc<KQuantKernels> },
}

impl RoutedExperts {
    /// The two constants the router tail needs, built once per layer.
    pub fn route_constants(stream: &Stream) -> Result<(Array, Array)> {
        Ok((
            Array::scalar(stream, 1e-20, MlxDType::F32)?,
            Array::scalar(stream, super::config::ROUTED_SCALING, MlxDType::F32)?,
        ))
    }
}

impl ExpertProjection {
    /// One expert per route: `x` is `[1, rows, 1 or top_k, 1, in]` and
    /// `route` is `[rows, top_k]` I32, the expert index of every route. The
    /// result is `[1, rows, top_k, 1, out]`.
    ///
    /// The route is taken as I32 because the three projections of a layer
    /// share one index array and casting it per projection would dispatch the
    /// same cast three times.
    ///
    /// The sorted-indices fast path is not taken. Measured on MLX 0.32.4, it
    /// reads the index array as a permutation and returns garbage for a
    /// selection in routing order (`[0,3,1,2]` gave row 2 the output of expert
    /// 1). Routing order is the reference's order, so the flag stays false.
    pub fn gather(&self, x: &Array, route: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => x.gather_mm(weight, None, Some(route), false),
            Self::Quant { weight, kernels } => {
                let [_, rows, slots, _, input] = *x.shape() else {
                    return Err(Error::Contract("expert input must be [1, rows, k, 1, in]"));
                };
                let top_k = route.shape()[1];
                let out = kernels.gather_matmul(weight, &x.reshape(&[rows, slots, input])?, route)?;
                out.reshape(&[1, rows, top_k, 1, weight.out])
            }
        }
    }
}

/// The token embedding: dense BF16 `[vocab, hidden]` or K-quant rows.
pub(crate) enum Embedding {
    Dense(Array),
    Quant { weight: QMatrix, kernels: Rc<KQuantKernels> },
}

impl Embedding {
    /// `tokens` `[1, rows]` I32 -> `[1, rows, hidden]` BF16.
    pub fn lookup(&self, tokens: &Array) -> Result<Array> {
        match self {
            Self::Dense(table) => table.take(tokens, 0),
            Self::Quant { weight, kernels } => {
                let rows = tokens.shape()[1];
                kernels
                    .rows(weight, &tokens.reshape(&[rows])?.cast(MlxDType::I32)?)?
                    .reshape(&[1, rows, weight.input])
            }
        }
    }
}

/// The query projection: HF's fused `q_proj` (query and gate interleaved per
/// head), or llama.cpp's split `attn_q` / `attn_gate`.
pub(crate) enum QueryGate {
    Fused(Linear),
    Split { query: Linear, gate: Linear },
}

/// Gated grouped-query attention. `q_gate` is twice `num_attention_heads *
/// head_dim` wide and its output interleaves the query and the output gate
/// per head: the reference views it as `[..., heads, 2 * head_dim]` and splits
/// the last axis, so head `h` carries its query in columns `[0, head_dim)` and
/// its gate in `[head_dim, 2 * head_dim)`. Splitting heads-then-gate instead
/// would rotate and attend the wrong values.
pub(crate) struct Attention {
    pub q_gate: QueryGate,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
}

/// The dense MLP of the leading `first_k_dense_replace` layers.
pub(crate) struct DenseMlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

/// The sparse MoE feed-forward of the routing layers.
pub(crate) struct RoutedExperts {
    /// Router projection as canonical `[hidden, experts]`, FP32.
    pub router: Array,
    /// Per-expert routing correction, FP32, `[experts]`.
    pub router_bias: Array,
    /// The router tail's two constants, FP32 scalars on the device.
    pub route_epsilon: Array,
    pub route_scale: Array,
    pub gate: ExpertProjection,
    pub up: ExpertProjection,
    pub down: ExpertProjection,
    pub shared_gate: Linear,
    pub shared_up: Linear,
    pub shared_down: Linear,
}

pub(crate) enum FeedForward {
    Dense(DenseMlp),
    Sparse(RoutedExperts),
}

pub(crate) struct Layer {
    pub input_norm: Array,
    pub post_norm: Array,
    pub attn: Attention,
    pub mlp: FeedForward,
}

pub(crate) struct Weights {
    pub embedding: Embedding,
    pub norm: Array,
    pub head: Linear,
    pub layers: Vec<Layer>,
}

/// Strict reader: every requested tensor must exist with the expected dtype and
/// shape, and nothing requested may be left over.
struct Take<'a> {
    map: &'a mut dyn Source,
    stream: &'a Stream,
}

impl Take<'_> {
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        let tensor = self
            .map
            .take(name)?
            .ok_or_else(|| Error::Other(format!("checkpoint is missing `{name}`")))?;
        if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
            return Err(Error::Other(format!(
                "`{name}`: expected BF16 {shape:?}, got {} {}",
                tensor.dtype(),
                tensor.shape()
            )));
        }
        Array::from_bytes(
            self.stream,
            shape,
            MlxDType::BF16,
            tensor
                .storage()
                .as_cpu()
                .ok_or(Error::Contract("checkpoint weights must be host tensors"))?,
        )
    }

    /// The router projection, stored BF16 but promoted to FP32 for the routing
    /// logits, and transposed to canonical `[in, out]`.
    fn router(&mut self, name: &str, experts: usize, hidden: usize) -> Result<Array> {
        let weight = self.bf16(name, &[experts, hidden])?;
        Ok(weight.cast(MlxDType::F32)?.transpose(&[1, 0])?)
    }

    fn router_bias(&mut self, name: &str, experts: usize) -> Result<Array> {
        let tensor = self
            .map
            .take(name)?
            .ok_or_else(|| Error::Other(format!("checkpoint is missing `{name}`")))?;
        if tensor.dtype() != DType::F32 || tensor.shape().dims() != [experts] {
            return Err(Error::Other(format!(
                "`{name}`: expected F32 [{experts}], got {} {}",
                tensor.dtype(),
                tensor.shape()
            )));
        }
        Array::from_bytes(
            self.stream,
            &[experts],
            MlxDType::F32,
            tensor
                .storage()
                .as_cpu()
                .ok_or(Error::Contract("checkpoint weights must be host tensors"))?,
        )
    }

    fn linear(&mut self, name: &str, out: usize, input: usize) -> Result<Linear> {
        Ok(Linear::Dense {
            weight: self
                .bf16(&format!("{name}.weight"), &[out, input])?
                .transpose(&[1, 0])?,
        })
    }

    /// Gated grouped-query attention: `q_proj` is `2 * heads * head_dim` wide
    /// (query heads then output gate), `k`/`v` are `kv_heads * head_dim`,
    /// and `o_proj` maps `heads * head_dim` back to `hidden`.
    fn attention(
        &mut self,
        base: &str,
        q_width: usize,
        kv_width: usize,
        hidden: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Attention> {
        Ok(Attention {
            q_gate: QueryGate::Fused(self.linear(&format!("{base}.q_proj"), q_width, hidden)?),
            k: self.linear(&format!("{base}.k_proj"), kv_width, hidden)?,
            v: self.linear(&format!("{base}.v_proj"), kv_width, hidden)?,
            o: self.linear(&format!("{base}.o_proj"), hidden, heads * head_dim)?,
        })
    }

    /// Stack one projection across every expert of a layer into `[experts, in, out]`.
    fn experts(
        &mut self,
        base: &str,
        projection: &str,
        count: usize,
        out: usize,
        input: usize,
    ) -> Result<ExpertProjection> {
        let mut stacked = Vec::with_capacity(count);
        for e in 0..count {
            let name = format!("{base}.experts.{e}.{projection}.weight");
            let weight = self.bf16(&name, &[out, input])?.transpose(&[1, 0])?;
            stacked.push(weight.expand_dims(&[0])?);
        }
        let weight = Array::concat(&stacked.iter().collect::<Vec<_>>(), 0)?;
        if weight.shape() != [count, input, out] {
            return Err(Error::Other(format!(
                "stacked `{base}.{projection}` has shape {:?}, expected [{count}, {input}, {out}]",
                weight.shape()
            )));
        }
        self.stream.eval(&[weight.clone()])?;
        Ok(ExpertProjection::Dense { weight })
    }
}

impl Weights {
    pub fn load(
        config: &Config,
        stream: &Stream,
        map: &mut dyn Source,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let head_dim = config.head_dim;
        let q_width = config.query_gate_width();
        let kv_width = config.kv_width();

        let mut take = Take {
            map,
            stream,
        };
        let constants = RoutedExperts::route_constants(stream)?;
        let embedding = Embedding::Dense(take.bf16("model.embed_tokens.weight", &[config.vocab_size, hidden])?);
        let norm = take.bf16("model.norm.weight", &[hidden])?;
        let head = take.linear("lm_head", config.vocab_size, hidden)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            let base = format!("model.layers.{layer}");
            let input_norm = take.bf16(&format!("{base}.input_layernorm.weight"), &[hidden])?;
            let post_norm =
                take.bf16(&format!("{base}.post_attention_layernorm.weight"), &[hidden])?;
            let attn = take.attention(
                &format!("{base}.self_attn"),
                q_width,
                kv_width,
                hidden,
                heads,
                head_dim,
            )?;

            let mlp = format!("{base}.mlp");
            let inter = config.moe_intermediate_size;
            let experts = config.n_routed_experts;
            let feed_forward = if config.routes_experts(layer) {
                let shared = format!("{mlp}.shared_experts");
                FeedForward::Sparse(RoutedExperts {
                    router: take.router(&format!("{mlp}.gate.weight"), experts, hidden)?,
                    router_bias: take.router_bias(&format!("{mlp}.gate.e_score_correction_bias"), experts)?,
                    route_epsilon: constants.0.clone(),
                    route_scale: constants.1.clone(),
                    gate: take.experts(&mlp, "gate_proj", experts, inter, hidden)?,
                    up: take.experts(&mlp, "up_proj", experts, inter, hidden)?,
                    down: take.experts(&mlp, "down_proj", experts, hidden, inter)?,
                    shared_gate: take.linear(&format!("{shared}.gate_proj"), inter, hidden)?,
                    shared_up: take.linear(&format!("{shared}.up_proj"), inter, hidden)?,
                    shared_down: take.linear(&format!("{shared}.down_proj"), hidden, inter)?,
                })
            } else {
                let dense = config.intermediate_size;
                FeedForward::Dense(DenseMlp {
                    gate: take.linear(&format!("{mlp}.gate_proj"), dense, hidden)?,
                    up: take.linear(&format!("{mlp}.up_proj"), dense, hidden)?,
                    down: take.linear(&format!("{mlp}.down_proj"), hidden, dense)?,
                })
            };

            layers.push(Layer {
                input_norm,
                post_norm,
                attn,
                mlp: feed_forward,
            });
        }

        let mut extra = take.map.leftovers();
        if !extra.is_empty() {
            extra.truncate(8);
            return Err(Error::Other(format!(
                "checkpoint has unrecognized text tensors: {}",
                extra.join(", ")
            )));
        }

        Ok(Self {
            embedding,
            norm,
            head,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The binding must select exactly one expert per row, in the order the
    /// router returns them. An expert scales its projected row by its index
    /// plus one, so a shifted or mispaired selection is visible.
    ///
    /// The CPU stream ignores `sorted_indices`, so this pins the selection and
    /// the operand order, not the flag. That flag only misbehaves on Metal:
    /// measured there, an unsorted selection with `sorted_indices` set gives
    /// row 1 the output of expert 1 instead of expert 2.
    #[test]
    fn cpu_gather_selects_one_expert_per_row() {
        let stream = Stream::cpu().unwrap();
        let (width, out) = (2, 2);
        let mut stacked = Vec::new();
        for scale in [1., 2., 3.] {
            stacked.push(
                Array::from_f32(&stream, &[width, out], &[scale, 0., 0., scale])
                    .unwrap()
                    .expand_dims(&[0])
                    .unwrap(),
            );
        }
        let weight = Array::concat(&stacked.iter().collect::<Vec<_>>(), 0).unwrap();
        let projection = ExpertProjection::Dense { weight };

        // The contract `gather` documents: `[1, rows, 1 or top_k, 1, in]`.
        // A 3-D input makes the route broadcast across every row.
        let x = Array::from_f32(
            &stream,
            &[1, 4, 1, 1, width],
            &[1., 2., 3., 4., 5., 6., 7., 8.],
        )
        .unwrap();
        let route = Array::from_i32(&stream, &[4, 1], &[0, 2, 1, 2]).unwrap();
        assert_eq!(
            projection.gather(&x, &route).unwrap().to_f32_vec().unwrap(),
            [1., 2., 9., 12., 10., 12., 21., 24.]
        );
    }
}
