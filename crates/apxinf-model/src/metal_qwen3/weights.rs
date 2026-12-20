//! Checkpoint loading and canonical weight geometry, independent of session state.

use super::config::{Qwen3Config, Variant};
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_loader::safetensors::MappedTensor;
use apxinf_mlx::fusions::{LosslessLinear, LosslessSwiGlu};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::collections::HashMap;
use std::rc::Rc;

/// Private MLX affine packing, derived once from the canonical weight.
struct Quantized {
    packed: Array,
    scales: Array,
    biases: Array,
    /// Decode weight width: `APXINF_QWEN3_W8_BITS` (8 default, 4 accepted).
    bits: i32,
}

impl Quantized {
    fn new(hf_weight: &Array) -> Result<Self> {
        let bits: i32 = match std::env::var("APXINF_QWEN3_W8_BITS").ok().as_deref() {
            Some("4") => 4,
            Some("6") => 6,
            _ => 8,
        };
        let [packed, scales, biases] = hf_weight.quantize(64, bits)?;
        Ok(Self {
            packed,
            scales,
            biases,
            bits,
        })
    }

    fn project(&self, x: &Array) -> Result<Array> {
        x.quantized_matmul(
            &self.packed,
            &self.scales,
            &self.biases,
            true,
            64,
            self.bits,
        )
    }

    fn gather(&self, ids: &Array) -> Result<Array> {
        self.packed.take(ids, 0)?.dequantize(
            &self.scales.take(ids, 0)?,
            &self.biases.take(ids, 0)?,
            64,
            self.bits,
        )
    }

    fn arrays(&self) -> Vec<Array> {
        vec![
            self.packed.clone(),
            self.scales.clone(),
            self.biases.clone(),
        ]
    }
}

pub(crate) struct Linear {
    pub canonical: Array,
    packed: Option<Quantized>,
}

impl Linear {
    fn new(canonical: Array, mixed: bool) -> Result<Self> {
        let packed = if mixed {
            Some(Quantized::new(&canonical.transpose(&[1, 0])?)?)
        } else {
            None
        };
        Ok(Self { canonical, packed })
    }

    pub fn call(&self, x: &Array) -> Result<Array> {
        // Accepted scoped lane: only a single row uses W8; prompt GEMMs keep BF16.
        if x.shape()[..x.shape().len() - 1].iter().product::<usize>() == 1 {
            if let Some(packed) = &self.packed {
                return packed.project(x);
            }
        }
        x.matmul(&self.canonical)
    }

    fn arrays(&self) -> Vec<Array> {
        let mut arrays = vec![self.canonical.clone()];
        if let Some(packed) = &self.packed {
            arrays.extend(packed.arrays());
        }
        arrays
    }
}

enum GateUp {
    Separate { gate: Array, up: Array },
    Fused(Linear),
}

pub(crate) struct LayerWeights {
    pub input_norm: Array,
    pub q_norm: Array,
    pub k_norm: Array,
    pub post_norm: Array,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    gate_up: GateUp,
    pub down: Linear,
}

enum Table {
    Bf16 {
        embedding: Array,
        output: Array,
        packed: Option<Box<LosslessLinear>>,
    },
    Quantized(Quantized),
}

pub(super) struct DenseProjections {
    pub qkv: LosslessLinear,
    pub output: LosslessLinear,
    pub down: LosslessLinear,
}

pub(super) struct PackedBlock {
    pub gate_up: LosslessSwiGlu,
    pub dense: Option<DenseProjections>,
}

pub(crate) struct Weights {
    table: Table,
    pub(super) packed: Option<Rc<PackedBlock>>,
    pub final_norm: Array,
    pub layers: Vec<LayerWeights>,
}

/// Both checkpoint sources lend their bytes for a single owned MLX upload.
pub(super) trait HostWeight {
    fn view(&self) -> Result<(&Shape, DType, &[u8])>;
}

impl HostWeight for Tensor {
    fn view(&self) -> Result<(&Shape, DType, &[u8])> {
        if self.device() != Device::Cpu {
            return Err(Error::UnsupportedDevice(self.device()));
        }
        let bytes = self
            .storage()
            .as_cpu()
            .ok_or_else(|| Error::Other("weight has no CPU storage".into()))?;
        Ok((self.shape(), self.dtype(), bytes))
    }
}

impl HostWeight for MappedTensor {
    fn view(&self) -> Result<(&Shape, DType, &[u8])> {
        let bytes = self.bytes().map_err(|e| Error::Other(e.to_string()))?;
        Ok((self.shape(), self.dtype(), bytes))
    }
}

fn take(
    map: &mut HashMap<String, impl HostWeight>,
    name: &str,
    shape: &[usize],
    stream: &Stream,
) -> Result<Array> {
    let tensor = map
        .remove(name)
        .ok_or_else(|| Error::Other(format!("Qwen3 missing weight `{name}`")))?;
    let (actual, dtype, bytes) = tensor.view()?;
    if actual.dims() != shape {
        return Err(Error::ShapeMismatch {
            expected: format!("{name} {shape:?}"),
            got: format!("{actual:?}"),
        });
    }
    if dtype != DType::BF16 {
        return Err(Error::UnsupportedDType {
            got: dtype,
            allowed: "Qwen3 checkpoint BF16",
        });
    }
    Array::from_bytes(stream, shape, MlxDType::BF16, bytes)
}

fn linear(
    map: &mut HashMap<String, impl HostWeight>,
    name: &str,
    input: usize,
    output: usize,
    stream: &Stream,
) -> Result<Array> {
    // Canonical [in,out] view of immutable HF [out,in]. Keep the private view:
    // forcing physical contiguity can select a different MLX M=1 reduction.
    take(map, name, &[output, input], stream)?.transpose(&[1, 0])
}

impl Weights {
    pub(super) fn load(
        config: &Qwen3Config,
        mut map: HashMap<String, impl HostWeight>,
        stream: &Stream,
        variant: Variant,
    ) -> Result<Self> {
        let h = config.hidden_size;
        let q = config.num_attention_heads * config.head_dim;
        let kv = config.num_key_value_heads * config.head_dim;
        let mixed = variant == Variant::MixedW8;
        let norm_dtype = if variant.compiled_block() {
            MlxDType::BF16
        } else {
            MlxDType::F32
        };
        let lossless = variant.lossless();
        let full = variant == Variant::Bf16LosslessFull;
        let mut qkv = Vec::new();
        let mut output = Vec::new();
        let mut down = Vec::new();
        let mut pairs = Vec::new();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let mut norm = |suffix: &str, size: usize| -> Result<Array> {
                take(&mut map, &format!("{p}.{suffix}.weight"), &[size], stream)?.cast(norm_dtype)
            };
            let input_norm = norm("input_layernorm", h)?;
            let post_norm = norm("post_attention_layernorm", h)?;
            let q_norm = norm("self_attn.q_norm", config.head_dim)?;
            let k_norm = norm("self_attn.k_norm", config.head_dim)?;
            let mut proj = |suffix: &str, input, output| {
                linear(
                    &mut map,
                    &format!("{p}.{suffix}.weight"),
                    input,
                    output,
                    stream,
                )
            };
            let gate = proj("mlp.gate_proj", h, config.intermediate_size)?;
            let up = proj("mlp.up_proj", h, config.intermediate_size)?;
            let gate_up = if mixed {
                let fused =
                    Array::concat(&[&gate.transpose(&[1, 0])?, &up.transpose(&[1, 0])?], 0)?
                        .transpose(&[1, 0])?;
                GateUp::Fused(Linear::new(fused, true)?)
            } else {
                if lossless {
                    pairs.push((gate.transpose(&[1, 0])?, up.transpose(&[1, 0])?));
                }
                GateUp::Separate { gate, up }
            };
            let mut layer = LayerWeights {
                input_norm,
                q_norm,
                k_norm,
                post_norm,
                q: Linear::new(proj("self_attn.q_proj", h, q)?, mixed)?,
                k: Linear::new(proj("self_attn.k_proj", h, kv)?, mixed)?,
                v: Linear::new(proj("self_attn.v_proj", h, kv)?, mixed)?,
                o: Linear::new(proj("self_attn.o_proj", q, h)?, mixed)?,
                gate_up,
                down: Linear::new(proj("mlp.down_proj", config.intermediate_size, h)?, mixed)?,
            };
            if full {
                // Materialize one [Q+K+V, H] buffer. Prefill keeps three
                // transposed views and the packed fallback sees the same rows.
                let joined = Array::concat(
                    &[
                        &layer.q.canonical.transpose(&[1, 0])?,
                        &layer.k.canonical.transpose(&[1, 0])?,
                        &layer.v.canonical.transpose(&[1, 0])?,
                    ],
                    0,
                )?;
                let view = |a, b| joined.slice_axis(0, a, b)?.transpose(&[1, 0]);
                layer.q.canonical = view(0, q)?;
                layer.k.canonical = view(q, q + kv)?;
                layer.v.canonical = view(q + kv, q + 2 * kv)?;
                qkv.push(joined);
                output.push(layer.o.canonical.transpose(&[1, 0])?);
                down.push(layer.down.canonical.transpose(&[1, 0])?);
            }
            // Materialize all projection packs together before loading the next layer.
            stream.eval(&layer.arrays())?;
            layers.push(layer);
        }
        // Validate duplicated tied storage before consuming either host tensor.
        if config.tie_word_embeddings {
            if let Some(head) = map.remove("lm_head.weight") {
                let embed = map
                    .get("model.embed_tokens.weight")
                    .ok_or_else(|| Error::Other("missing tied embedding".into()))?;
                if head.view()? != embed.view()? {
                    return Err(Error::Other(
                        "Qwen3 tied lm_head differs from embedding checkpoint bytes".into(),
                    ));
                }
            }
        }
        let embedding = take(
            &mut map,
            "model.embed_tokens.weight",
            &[config.vocab_size, h],
            stream,
        )?;
        let table = if mixed {
            if !config.tie_word_embeddings {
                return Err(Error::Other(
                    "mixed-w8 requires the tied embedding/head table".into(),
                ));
            }
            let table = Quantized::new(&embedding)?;
            stream.eval(&table.arrays())?;
            drop(embedding);
            Table::Quantized(table)
        } else {
            let output = if config.tie_word_embeddings {
                embedding.transpose(&[1, 0])?
            } else {
                linear(&mut map, "lm_head.weight", h, config.vocab_size, stream)?
            };
            stream.eval(&[embedding.clone(), output.clone()])?;
            let packed = if lossless {
                Some(Box::new(LosslessLinear::prepare(stream, &embedding)?))
            } else {
                None
            };
            Table::Bf16 {
                embedding,
                output,
                packed,
            }
        };
        let final_norm = take(&mut map, "model.norm.weight", &[h], stream)?.cast(norm_dtype)?;
        // An unexpected tensor can indicate a biased, hybrid or quantized model.
        if !map.is_empty() {
            let mut names: Vec<_> = map.keys().cloned().collect();
            names.sort();
            names.truncate(5);
            return Err(Error::Other(format!(
                "unconsumed Qwen3 checkpoint tensors: {}",
                names.join(", ")
            )));
        }
        stream.eval(&[final_norm.clone()])?;
        let packed = if lossless {
            let dense = if full {
                Some(DenseProjections {
                    qkv: LosslessLinear::prepare_many(stream, &qkv)?,
                    output: LosslessLinear::prepare_many(stream, &output)?,
                    down: LosslessLinear::prepare_many(stream, &down)?,
                })
            } else {
                None
            };
            Some(Rc::new(PackedBlock {
                gate_up: LosslessSwiGlu::prepare(stream, &pairs)?,
                dense,
            }))
        } else {
            None
        };
        Ok(Self {
            table,
            packed,
            final_norm,
            layers,
        })
    }

    pub fn block_arrays(&self, index: usize) -> Result<Vec<Array>> {
        let layer = &self.layers[index];
        let mut args = vec![
            layer.input_norm.clone(),
            layer.q_norm.clone(),
            layer.k_norm.clone(),
            layer.post_norm.clone(),
        ];
        let dense = self.packed.as_ref().and_then(|p| p.dense.as_ref());
        if let Some(p) = dense {
            args.extend_from_slice(p.qkv.operands(index)?);
            args.extend_from_slice(p.output.operands(index)?);
        } else {
            args.extend([&layer.q, &layer.k, &layer.v, &layer.o].map(|m| m.canonical.clone()));
        }
        match (&self.packed, &layer.gate_up) {
            (Some(p), _) => args.extend_from_slice(p.gate_up.operands(index)?),
            (None, GateUp::Separate { gate, up }) => args.extend([gate.clone(), up.clone()]),
            _ => {
                return Err(Error::Contract(
                    "W8 has no inherited compiled decoder block",
                ))
            }
        }
        if let Some(p) = dense {
            args.extend_from_slice(p.down.operands(index)?);
        } else {
            args.push(layer.down.canonical.clone());
        }
        Ok(args)
    }

    pub fn embed(&self, ids: &Array) -> Result<Array> {
        match &self.table {
            Table::Bf16 { embedding, .. } => embedding.take(ids, 0),
            Table::Quantized(table) => table.gather(ids),
        }
    }

    pub fn project(&self, x: &Array) -> Result<Array> {
        match &self.table {
            Table::Bf16 {
                packed: Some(head), ..
            } if matches!(x.shape(), [1, 1, _]) => head.call(x),
            Table::Bf16 { output, .. } => x.matmul(output),
            Table::Quantized(table) => table.project(x),
        }
    }
}

impl LayerWeights {
    pub fn arrays(&self) -> Vec<Array> {
        let mut arrays = vec![
            self.input_norm.clone(),
            self.q_norm.clone(),
            self.k_norm.clone(),
            self.post_norm.clone(),
        ];
        for projection in [&self.q, &self.k, &self.v, &self.o, &self.down] {
            arrays.extend(projection.arrays());
        }
        match &self.gate_up {
            GateUp::Separate { gate, up } => arrays.extend([gate.clone(), up.clone()]),
            GateUp::Fused(projection) => arrays.extend(projection.arrays()),
        }
        arrays
    }

    pub fn gate_up(&self, x: &Array) -> Result<(Array, Array)> {
        match &self.gate_up {
            GateUp::Separate { gate, up } => Ok((x.matmul(gate)?, x.matmul(up)?)),
            GateUp::Fused(projection) => {
                let projected = projection.call(x)?;
                let axis = projected.shape().len() - 1;
                let width = projected.shape()[axis] / 2;
                Ok((
                    projected.slice_axis(axis, 0, width)?,
                    projected.slice_axis(axis, width, width * 2)?,
                ))
            }
        }
    }
}
