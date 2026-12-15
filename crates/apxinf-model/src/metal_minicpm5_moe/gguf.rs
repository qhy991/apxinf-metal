//! Reads the MiniCPM5 MoE weights out of a llama.cpp `minicpm5_moe` GGUF —
//! including the LES `expert_major_packed` files the official iOS app ships —
//! and hands them to [`Weights::load`](super::weights::Weights::load) under the
//! Hugging Face names and shapes.
//!
//! The quantized bytes are the same ones llama.cpp reads; this path dequantizes
//! each tensor to BF16 on demand, so the reference forward pass can run on the
//! exact weights llama.cpp serves.
//!
//! GGUF stores linears as `ne = [in, out]`, i.e. row-major `[out, in]`, which
//! is the Hugging Face layout already. Two tensors differ structurally:
//! llama.cpp splits HF's per-head interleaved `q_proj` into `attn_q` and
//! `attn_gate` (`conversion/minicpm.py`), and stacks the routed experts into
//! one expert-major blob per layer. Both are undone here.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_loader::gguf::{GgufIndex, GgufTensorInfo};
use apxinf_loader::kquant;
use half::bf16;
use serde::Deserialize;
use serde_json::json;
use super::config::Config;
use super::weights::{Attention, DenseMlp, Embedding, ExpertProjection, FeedForward, Layer, Linear, QueryGate, RoutedExperts, Weights};
use apxinf_mlx::kquant::{KQuant, KQuantKernels, QExperts, QMatrix};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::collections::BTreeSet;
use std::rc::Rc;
use std::path::Path;

const GGML_TYPE_F32: u32 = 0;

#[derive(Deserialize)]
struct Layout {
    layout: String,
    layers: Vec<LayoutLayer>,
}

#[derive(Deserialize)]
struct LayoutLayer {
    layer: usize,
    groups: Vec<LayoutGroup>,
}

#[derive(Deserialize)]
struct LayoutGroup {
    expert_begin: usize,
    expert_count: usize,
    expert_stride: usize,
    tensor_name: String,
    tensors: Vec<LayoutTensor>,
}

#[derive(Deserialize)]
struct LayoutTensor {
    tensor_family: String,
    offset_in_expert: usize,
    bytes_per_expert: usize,
    #[serde(rename = "type")]
    kind: String,
}

/// Where one routed expert projection lives in the packed blob.
struct ExpertSlice {
    blob: usize,
    stride: usize,
    offset: usize,
    bytes: usize,
    ggml_type: u32,
}

pub(crate) struct GgufSource {
    index: GgufIndex,
    heads: usize,
    head_dim: usize,
    hidden: usize,
    expert_inter: usize,
    /// `(layer, family) -> slice`, family one of `gate`/`up`/`down`.
    experts: std::collections::HashMap<(usize, &'static str), (usize, ExpertSlice)>,
    /// GGUF tensors not yet consumed, for the end-of-load leftover check.
    unread: BTreeSet<String>,
    path: std::path::PathBuf,
    mapped_bytes: usize,
    copied_bytes: usize,
    /// The current layer's mapped expert blob, shared by its three families.
    blob_cache: std::collections::HashMap<usize, Array>,
}

fn ggml_type_of(name: &str) -> Result<u32> {
    match name {
        "Q3_K" => Ok(kquant::GGML_TYPE_Q3_K),
        "Q4_K" => Ok(kquant::GGML_TYPE_Q4_K),
        "Q6_K" => Ok(kquant::GGML_TYPE_Q6_K),
        other => Err(Error::Other(format!("LES expert type {other} is not supported"))),
    }
}

fn meta_u(index: &GgufIndex, key: &str) -> Result<usize> {
    index
        .metadata
        .get(key)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| Error::Other(format!("GGUF is missing `{key}`")))
}

fn meta_f(index: &GgufIndex, key: &str) -> Result<f64> {
    index
        .metadata
        .get(key)
        .and_then(|v| v.as_f32().map(f64::from).or_else(|| v.as_f64()))
        .ok_or_else(|| Error::Other(format!("GGUF is missing `{key}`")))
}

impl GgufSource {
    pub fn open(path: &Path) -> Result<Self> {
        let index = apxinf_loader::gguf::index(path).map_err(Error::Other)?;
        match index.metadata.get("general.architecture").and_then(|v| v.as_str()) {
            Some("minicpm5_moe") => {}
            other => {
                return Err(Error::Other(format!(
                    "GGUF architecture {other:?} is not minicpm5_moe"
                )))
            }
        }
        let heads = meta_u(&index, "minicpm5_moe.attention.head_count")?;
        let head_dim = meta_u(&index, "minicpm5_moe.attention.key_length")?;
        let hidden = meta_u(&index, "minicpm5_moe.embedding_length")?;
        let expert_inter = meta_u(&index, "minicpm5_moe.expert_feed_forward_length")?;

        let mut experts = std::collections::HashMap::new();
        let mut packed = BTreeSet::new();
        if let Some(raw) = index.metadata.get("les.moe.layout").and_then(|v| v.as_str()) {
            let layout: Layout = serde_json::from_str(raw)
                .map_err(|e| Error::Other(format!("les.moe.layout: {e}")))?;
            if layout.layout != "expert_major_packed" {
                return Err(Error::Other(format!("LES layout `{}` is not supported", layout.layout)));
            }
            for layer in &layout.layers {
                for group in &layer.groups {
                    let blob = index
                        .tensors
                        .iter()
                        .position(|t| t.name == group.tensor_name)
                        .ok_or_else(|| Error::Other(format!("LES blob `{}` missing", group.tensor_name)))?;
                    packed.insert(group.tensor_name.clone());
                    for t in &group.tensors {
                        let family: &'static str = match t.tensor_family.as_str() {
                            "ffn_gate_exps" => "gate",
                            "ffn_up_exps" => "up",
                            "ffn_down_exps" => "down",
                            other => {
                                return Err(Error::Other(format!("LES family `{other}` is not supported")))
                            }
                        };
                        let slice = ExpertSlice {
                            blob,
                            stride: group.expert_stride,
                            offset: t.offset_in_expert,
                            bytes: t.bytes_per_expert,
                            ggml_type: ggml_type_of(&t.kind)?,
                        };
                        if group.expert_begin != 0 {
                            return Err(Error::Other("LES expert groups must start at expert 0".into()));
                        }
                        experts.insert((layer.layer, family), (group.expert_count, slice));
                    }
                }
            }
        }

        let unread = index
            .tensors
            .iter()
            .map(|t| t.name.clone())
            // The trained prefetch predictors only steer I/O in llama.cpp; the
            // forward pass never reads them.
            .filter(|n| !n.ends_with("ffn_gate_inp_pred.weight") && !n.ends_with("ffn_gate_inp_pred_prev.weight"))
            .collect();
        let mut source = Self {
            index,
            heads,
            head_dim,
            hidden,
            expert_inter,
            experts,
            unread,
            blob_cache: std::collections::HashMap::new(),
            path: path.to_path_buf(),
            mapped_bytes: 0,
            copied_bytes: 0,
        };
        for name in packed {
            source.unread.remove(&name);
        }
        Ok(source)
    }

    /// The Hugging Face `config.json` equivalent of the GGUF metadata, so the
    /// family's own config validation decides what it accepts.
    pub fn config_json(&self) -> Result<String> {
        let i = &self.index;
        let a = "minicpm5_moe";
        let hidden = meta_u(i, &format!("{a}.embedding_length"))?;
        let vocab = self
            .index
            .tensor("token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .ok_or_else(|| Error::Other("GGUF has no token_embd.weight".into()))?;
        let value = json!({
            "model_type": "minicpm5_moe",
            "hidden_size": hidden,
            "intermediate_size": meta_u(i, &format!("{a}.feed_forward_length"))?,
            "num_hidden_layers": meta_u(i, &format!("{a}.block_count"))?,
            "num_attention_heads": self.heads,
            "num_key_value_heads": meta_u(i, &format!("{a}.attention.head_count_kv"))?,
            "head_dim": self.head_dim,
            "vocab_size": vocab,
            "max_position_embeddings": meta_u(i, &format!("{a}.context_length"))?,
            "rms_norm_eps": meta_f(i, &format!("{a}.attention.layer_norm_rms_epsilon"))?,
            "rope_theta": meta_f(i, &format!("{a}.rope.freq_base"))?,
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "moe_intermediate_size": meta_u(i, &format!("{a}.expert_feed_forward_length"))?,
            "n_routed_experts": meta_u(i, &format!("{a}.expert_count"))?,
            "n_shared_experts": meta_u(i, &format!("{a}.expert_shared_count"))?,
            "num_experts_per_tok": meta_u(i, &format!("{a}.expert_used_count"))?,
            "first_k_dense_replace": meta_u(i, &format!("{a}.leading_dense_block_count"))?,
            "routed_scaling_factor": meta_f(i, &format!("{a}.expert_weights_scale"))?,
            "use_gated_attention": true,
        });
        Ok(value.to_string())
    }

    fn info(&self, name: &str) -> Result<GgufTensorInfo> {
        self.index
            .tensor(name)
            .cloned()
            .ok_or_else(|| Error::Other(format!("GGUF is missing `{name}`")))
    }

    /// Dequantize a whole GGUF tensor to FP32, row-major `[ne1, ne0]`.
    fn read_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let info = self.info(name)?;
        let count: usize = info.ne.iter().product();
        let mut out = vec![0f32; count];
        if info.ggml_type == GGML_TYPE_F32 {
            let bytes = self.index.bytes(&info, count * 4).map_err(Error::Other)?;
            for (o, b) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes(b.try_into().unwrap());
            }
        } else {
            let len = kquant::row_bytes(info.ggml_type, count)
                .ok_or_else(|| Error::Other(format!("`{name}`: ggml type {} unsupported", info.ggml_type)))?;
            let bytes = self.index.bytes(&info, len).map_err(Error::Other)?;
            kquant::dequantize(info.ggml_type, bytes, &mut out).map_err(Error::Other)?;
        }
        self.unread.remove(name);
        Ok((out, info.ne.iter().rev().copied().collect()))
    }

    fn expert_f32(&self, layer: usize, family: &'static str, expert: usize, count: usize) -> Result<Vec<f32>> {
        let (experts, slice) = self
            .experts
            .get(&(layer, family))
            .ok_or_else(|| Error::Other(format!("LES layout has no {family} experts for layer {layer}")))?;
        if expert >= *experts {
            return Err(Error::Other(format!("expert {expert} out of range for layer {layer}")));
        }
        if kquant::row_bytes(slice.ggml_type, count) != Some(slice.bytes) {
            return Err(Error::Other(format!(
                "layer {layer} {family}: {} bytes per expert do not hold {count} weights",
                slice.bytes
            )));
        }
        let blob = &self.index.tensors[slice.blob];
        let start = blob.start + expert * slice.stride + slice.offset;
        let bytes = self
            .index
            .mmap
            .get(start..start + slice.bytes)
            .ok_or_else(|| Error::Other(format!("layer {layer} expert {expert} out of bounds")))?;
        let mut out = vec![0f32; count];
        kquant::dequantize(slice.ggml_type, bytes, &mut out).map_err(Error::Other)?;
        Ok(out)
    }

    /// The tensor that the safetensors checkpoint would carry under the HF
    /// name `name`, or `None` if this GGUF has no equivalent.
    pub fn take(&mut self, name: &str) -> Result<Option<Tensor>> {
        let parts: Vec<&str> = name.split('.').collect();
        let tensor = match parts.as_slice() {
            ["model", "embed_tokens", "weight"] => self.bf16("token_embd.weight")?,
            ["model", "norm", "weight"] => self.bf16("output_norm.weight")?,
            ["lm_head", "weight"] => self.bf16("output.weight")?,
            ["model", "layers", l, rest @ ..] => {
                let l: usize = l.parse().map_err(|_| Error::Other(format!("bad layer in `{name}`")))?;
                let blk = format!("blk.{l}");
                match rest {
                    ["input_layernorm", "weight"] => self.bf16(&format!("{blk}.attn_norm.weight"))?,
                    ["post_attention_layernorm", "weight"] => self.bf16(&format!("{blk}.ffn_norm.weight"))?,
                    ["self_attn", "q_proj", "weight"] => self.query_gate(&blk)?,
                    ["self_attn", p, "weight"] => {
                        let g = match *p {
                            "k_proj" => "attn_k",
                            "v_proj" => "attn_v",
                            "o_proj" => "attn_output",
                            _ => return Ok(None),
                        };
                        self.bf16(&format!("{blk}.{g}.weight"))?
                    }
                    ["mlp", "gate", "weight"] => self.bf16(&format!("{blk}.ffn_gate_inp.weight"))?,
                    ["mlp", "gate", "e_score_correction_bias"] => {
                        let (data, shape) = self.read_f32(&format!("{blk}.exp_probs_b.bias"))?;
                        f32_tensor(shape, &data)?
                    }
                    ["mlp", "shared_experts", p, "weight"] => {
                        let g = dense_name(p).ok_or_else(|| Error::Other(format!("bad `{name}`")))?;
                        self.bf16(&format!("{blk}.{g}_shexp.weight"))?
                    }
                    ["mlp", "experts", e, p, "weight"] => {
                        let e: usize = e.parse().map_err(|_| Error::Other(format!("bad expert in `{name}`")))?;
                        let family = match *p {
                            "gate_proj" => "gate",
                            "up_proj" => "up",
                            "down_proj" => "down",
                            _ => return Ok(None),
                        };
                        let (hidden, inter) = (self.hidden, self.expert_inter);
                        let shape = if family == "down" { vec![hidden, inter] } else { vec![inter, hidden] };
                        let data = self.expert_f32(l, family, e, hidden * inter)?;
                        bf16_tensor(shape, &data)?
                    }
                    ["mlp", p, "weight"] => {
                        let g = dense_name(p).ok_or_else(|| Error::Other(format!("bad `{name}`")))?;
                        self.bf16(&format!("{blk}.{g}.weight"))?
                    }
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(tensor))
    }

    fn bf16(&mut self, gguf: &str) -> Result<Tensor> {
        let (data, shape) = self.read_f32(gguf)?;
        bf16_tensor(shape, &data)
    }

    /// Rebuild HF's `q_proj` rows: per head, `head_dim` query rows then
    /// `head_dim` gate rows.
    fn query_gate(&mut self, blk: &str) -> Result<Tensor> {
        let (q, q_shape) = self.read_f32(&format!("{blk}.attn_q.weight"))?;
        let (g, g_shape) = self.read_f32(&format!("{blk}.attn_gate.weight"))?;
        let width = self.heads * self.head_dim;
        if q_shape.len() != 2 || q_shape != g_shape || q_shape[0] != width {
            return Err(Error::Other(format!(
                "{blk}: attn_q {q_shape:?} / attn_gate {g_shape:?} do not match {width} rows"
            )));
        }
        let cols = q_shape[1];
        let block = self.head_dim * cols;
        let mut out = Vec::with_capacity(2 * q.len());
        for h in 0..self.heads {
            out.extend_from_slice(&q[h * block..(h + 1) * block]);
            out.extend_from_slice(&g[h * block..(h + 1) * block]);
        }
        bf16_tensor(vec![2 * width, cols], &out)
    }

    /// GGUF tensors that nothing consumed. Expert blobs and predictor tensors
    /// are accounted for separately and never listed.
    pub fn leftovers(&self) -> Vec<String> {
        self.unread.iter().cloned().collect()
    }
}

impl GgufSource {
    /// `len` bytes at absolute offset `start` as a device array aliasing the
    /// file (no copy). A refused zero-copy mapping is counted, not hidden.
    fn map(&mut self, stream: &Stream, start: usize, len: usize) -> Result<Array> {
        let (array, zero_copy) = Array::map_file(stream, &self.path, start as u64, len as u64)?;
        self.mapped_bytes += len;
        if !zero_copy {
            self.copied_bytes += len;
        }
        Ok(array)
    }

    /// Bytes mapped for the quantized weights, and how many of them MLX had
    /// to copy because Metal refused the mapping.
    pub fn mapping_stats(&self) -> (usize, usize) {
        (self.mapped_bytes, self.copied_bytes)
    }

    /// Quantized weights: every K-quant tensor stays in its GGUF block format
    /// on the device and is computed in place by `kernels`; F32 norms become
    /// BF16, and the router stays F32.
    pub fn load_quantized(
        &mut self,
        config: &Config,
        stream: &Stream,
        kernels: Rc<KQuantKernels>,
    ) -> Result<Weights> {
        let hidden = config.hidden_size;
        let constants = RoutedExperts::route_constants(stream)?;
        let matrix = |this: &mut Self, name: &str, out: usize, input: usize| -> Result<QMatrix> {
            let info = this.info(name)?;
            if info.ne != [input, out] {
                return Err(Error::Other(format!("`{name}`: ne {:?}, expected [{input}, {out}]", info.ne)));
            }
            let kind = KQuant::from_ggml(info.ggml_type)
                .ok_or_else(|| Error::Other(format!("`{name}`: ggml type {} is not a K-quant", info.ggml_type)))?;
            let len = out * kind.row_bytes(input);
            this.index.bytes(&info, len).map_err(Error::Other)?;
            let bytes = this.map(stream, info.start, len)?;
            this.unread.remove(name);
            Ok(QMatrix { bytes, kind, out, input })
        };
        let linear = |this: &mut Self, name: &str, out: usize, input: usize| -> Result<Linear> {
            Ok(Linear::Quant { weight: matrix(this, name, out, input)?, kernels: kernels.clone() })
        };
        let norm = |this: &mut Self, name: &str| -> Result<Array> {
            let (data, shape) = this.read_f32(name)?;
            if shape != [hidden] {
                return Err(Error::Other(format!("`{name}`: shape {shape:?}, expected [{hidden}]")));
            }
            Array::from_f32(stream, &shape, &data)?.cast(MlxDType::BF16)
        };

        let embedding = Embedding::Quant {
            weight: matrix(self, "token_embd.weight", config.vocab_size, hidden)?,
            kernels: kernels.clone(),
        };
        let norm_out = norm(self, "output_norm.weight")?;
        let head = linear(self, "output.weight", config.vocab_size, hidden)?;

        let heads = config.num_attention_heads * config.head_dim;
        let kv = config.kv_width();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            let blk = format!("blk.{layer}");
            let attn = Attention {
                q_gate: QueryGate::Split {
                    query: linear(self, &format!("{blk}.attn_q.weight"), heads, hidden)?,
                    gate: linear(self, &format!("{blk}.attn_gate.weight"), heads, hidden)?,
                },
                k: linear(self, &format!("{blk}.attn_k.weight"), kv, hidden)?,
                v: linear(self, &format!("{blk}.attn_v.weight"), kv, hidden)?,
                o: linear(self, &format!("{blk}.attn_output.weight"), hidden, heads)?,
            };
            let mlp = if config.routes_experts(layer) {
                let inter = config.moe_intermediate_size;
                let experts = config.n_routed_experts;
                let (router, shape) = self.read_f32(&format!("{blk}.ffn_gate_inp.weight"))?;
                if shape != [experts, hidden] {
                    return Err(Error::Other(format!("{blk} router shape {shape:?}")));
                }
                let router = Array::from_f32(stream, &shape, &router)?.transpose(&[1, 0])?;
                let (bias, shape) = self.read_f32(&format!("{blk}.exp_probs_b.bias"))?;
                if shape != [experts] {
                    return Err(Error::Other(format!("{blk} router bias shape {shape:?}")));
                }
                let router_bias = Array::from_f32(stream, &shape, &bias)?;
                let expert = |this: &mut Self, family: &'static str, out: usize, input: usize| -> Result<ExpertProjection> {
                    let (count, slice) = this
                        .experts
                        .get(&(layer, family))
                        .ok_or_else(|| Error::Other(format!("LES layout has no {family} experts for layer {layer}")))?;
                    let kind = KQuant::from_ggml(slice.ggml_type)
                        .ok_or_else(|| Error::Other("LES expert type is not a K-quant".into()))?;
                    if *count != experts || out * kind.row_bytes(input) != slice.bytes {
                        return Err(Error::Other(format!("layer {layer} {family} experts do not match the config")));
                    }
                    let (blob_index, stride, offset) = (slice.blob, slice.stride, slice.offset);
                    let blob_info = this.index.tensors[blob_index].clone();
                    let len = experts * stride;
                    this.index.bytes(&blob_info, len).map_err(Error::Other)?;
                    // The three families share one blob; map it once per layer.
                    let blob = match this.blob_cache.get(&blob_index) {
                        Some(array) => array.clone(),
                        None => {
                            let array = this.map(stream, blob_info.start, len)?;
                            this.blob_cache.insert(blob_index, array.clone());
                            array
                        }
                    };
                    Ok(ExpertProjection::Quant {
                        weight: QExperts {
                            blob,
                            kind,
                            experts,
                            expert_stride: stride,
                            offset,
                            out,
                            input,
                        },
                        kernels: kernels.clone(),
                    })
                };
                FeedForward::Sparse(RoutedExperts {
                    router,
                    router_bias,
                    route_epsilon: constants.0.clone(),
                    route_scale: constants.1.clone(),
                    gate: expert(self, "gate", inter, hidden)?,
                    up: expert(self, "up", inter, hidden)?,
                    down: expert(self, "down", hidden, inter)?,
                    shared_gate: linear(self, &format!("{blk}.ffn_gate_shexp.weight"), inter, hidden)?,
                    shared_up: linear(self, &format!("{blk}.ffn_up_shexp.weight"), inter, hidden)?,
                    shared_down: linear(self, &format!("{blk}.ffn_down_shexp.weight"), hidden, inter)?,
                })
            } else {
                let dense = config.intermediate_size;
                FeedForward::Dense(DenseMlp {
                    gate: linear(self, &format!("{blk}.ffn_gate.weight"), dense, hidden)?,
                    up: linear(self, &format!("{blk}.ffn_up.weight"), dense, hidden)?,
                    down: linear(self, &format!("{blk}.ffn_down.weight"), hidden, dense)?,
                })
            };
            let input_norm = norm(self, &format!("{blk}.attn_norm.weight"))?;
            let post_norm = norm(self, &format!("{blk}.ffn_norm.weight"))?;
            layers.push(Layer { input_norm, post_norm, attn, mlp });
            self.blob_cache.clear();
        }
        let left = self.leftovers();
        if !left.is_empty() {
            return Err(Error::Other(format!("GGUF has unread tensors: {}", left[..left.len().min(8)].join(", "))));
        }
        Ok(Weights { embedding, norm: norm_out, head, layers })
    }
}

fn dense_name(projection: &str) -> Option<&'static str> {
    match projection {
        "gate_proj" => Some("ffn_gate"),
        "up_proj" => Some("ffn_up"),
        "down_proj" => Some("ffn_down"),
        _ => None,
    }
}

fn bf16_tensor(shape: Vec<usize>, data: &[f32]) -> Result<Tensor> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    Tensor::from_raw(Shape::from(shape), DType::BF16, Device::Cpu, bytes)
}

fn f32_tensor(shape: Vec<usize>, data: &[f32]) -> Result<Tensor> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::from_raw(Shape::from(shape), DType::F32, Device::Cpu, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(dir: &Path, tag: &str) -> Vec<f32> {
        let bytes = std::fs::read(dir.join(format!("{tag}.f32"))).unwrap();
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    fn assert_exact(tag: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{tag}: length");
        let bad = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(bad, 0, "{tag}: {bad} of {} values differ from gguf-py", got.len());
    }

    /// Bit-exact dequantization against gguf-py on real tensors of the LES
    /// GGUF: Q4_K embedding rows, Q6_K head rows, both `attn_v` types, and one
    /// packed Q3_K expert's three projections.
    ///
    /// `APXINF_MINICPM5_GGUF=<file> APXINF_MINICPM5_KQUANT_REF=<dir>` where the
    /// directory holds `scripts/kquant_reference.py` output.
    #[test]
    #[ignore = "needs the LES GGUF and gguf-py reference rows"]
    fn dequantization_matches_gguf_py_on_the_les_file() {
        let path = std::env::var("APXINF_MINICPM5_GGUF").expect("APXINF_MINICPM5_GGUF");
        let refs = std::path::PathBuf::from(std::env::var("APXINF_MINICPM5_KQUANT_REF").expect("ref dir"));
        let mut src = GgufSource::open(Path::new(&path)).unwrap();

        let (embd, _) = src.read_f32("token_embd.weight").unwrap();
        assert_exact("token_embd", &embd[..4 * 2048], &reference(&refs, "token_embd.r0-3"));
        let (head, _) = src.read_f32("output.weight").unwrap();
        assert_exact("output", &head[..4 * 2048], &reference(&refs, "output.r0-3"));
        for l in [1, 2] {
            let (v, shape) = src.read_f32(&format!("blk.{l}.attn_v.weight")).unwrap();
            assert_eq!(shape, vec![256, 2048]);
            assert_exact("attn_v", &v, &reference(&refs, &format!("blk.{l}.attn_v")));
        }
        for (family, tag) in [("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"), ("down", "ffn_down_exps")] {
            let got = src.expert_f32(1, family, 7, 2048 * 512).unwrap();
            assert_exact(tag, &got, &reference(&refs, &format!("blk.1.{tag}.e7")));
        }
    }
}
