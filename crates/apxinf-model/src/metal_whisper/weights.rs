//! Strict checkpoint loading for Whisper-large-v3-turbo-4bit.
//!
//! Every stored tensor is taken by name with an exact shape and dtype, and any
//! key left behind fails the load. Affine projections keep the checkpoint's
//! packed `U32` rows: `apxinf_mlx::load_safetensors` surfaces them as `U32` at
//! the load boundary, which is the same unsigned reinterpretation
//! `metal_lfm3/q4.rs` performs from its leaf tensors, so the packed array is
//! taken as stored under a `U32` dtype check. Re-reading it through
//! `Array::from_bytes` would reinterpret nothing and only copy every packed row
//! to the host and back. The two stride-2
//! convolutions arrive already in MLX `[out, kernel, in]` layout, so, unlike a
//! PyTorch export, they are not transposed here.
//!
//! The public types below are read by the encoder and decoder unit that lands
//! next, after this skeleton's strict loader consumes the checkpoint.
#![allow(dead_code)]
use super::config::{BITS, GROUP_SIZE};
use super::config::Config;
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::collections::HashMap;
use std::path::Path;

/// One affine group-64 4-bit projection: packed `U32` `[out, in/8]` weight,
/// `F16` `[out, in/64]` scales and biases, and an optional `F16` `[out]` bias.
///
/// Whisper's key projections and the token table store no bias; the
/// query, value, output and both MLP projections do.
pub struct QLinear {
    pub weight: Array,
    pub scales: Array,
    pub biases: Array,
    pub bias: Option<Array>,
}

impl QLinear {
    /// `nn.QuantizedLinear` with `addmm`-style bias: `x [.., in] @ W^T -> [.., out]`.
    pub fn apply(&self, x: &Array) -> Result<Array> {
        let y = x.quantized_matmul(
            &self.weight,
            &self.scales,
            &self.biases,
            true,
            GROUP_SIZE as i32,
            BITS,
        )?;
        match &self.bias {
            Some(bias) => y.add(bias),
            None => Ok(y),
        }
    }

    /// Gather `ids` rows of the tied table and dequantize only those rows to
    /// `F16 [ids, in]` — the input side of the quantized token embedding. The
    /// tied output projection instead runs [`apply`](Self::apply) over the
    /// whole table.
    pub fn take_rows(&self, ids: &Array) -> Result<Array> {
        let packed = self.weight.take(ids, 0)?;
        let scales = self.scales.take(ids, 0)?;
        let biases = self.biases.take(ids, 0)?;
        packed.dequantize(&scales, &biases, GROUP_SIZE as i32, BITS)
    }
}

/// A LayerNorm pair as stored (`F16` weight and bias over `state`).
pub struct Norm {
    pub weight: Array,
    pub bias: Array,
}

/// A `F16` convolution in MLX `[out, kernel, in]` layout with its bias.
pub struct Conv {
    pub weight: Array,
    pub bias: Array,
}

pub struct Attention {
    pub query: QLinear,
    pub key: QLinear,
    pub value: QLinear,
    pub out: QLinear,
}

pub struct Mlp {
    pub mlp1: QLinear,
    pub mlp2: QLinear,
}

pub struct EncoderLayer {
    pub attn_ln: Norm,
    pub attn: Attention,
    pub mlp_ln: Norm,
    pub mlp: Mlp,
}

pub struct DecoderLayer {
    pub attn_ln: Norm,
    pub attn: Attention,
    pub cross_attn_ln: Norm,
    pub cross_attn: Attention,
    pub mlp_ln: Norm,
    pub mlp: Mlp,
}

/// Everything the checkpoint stores, plus the sinusoid it does not.
pub struct Weights {
    pub conv1: Conv,
    pub conv2: Conv,
    pub ln_post: Norm,
    pub encoder_layers: Vec<EncoderLayer>,
    /// Sinusoidal positions `[n_audio_ctx, n_audio_state]`, computed at load.
    pub encoder_sinusoid: Array,
    /// Token table, tied with the decoder output projection.
    pub token_embedding: QLinear,
    pub positional_embedding: Array,
    pub ln: Norm,
    pub decoder_layers: Vec<DecoderLayer>,
}

/// A remove-by-name reader over the loaded checkpoint map.
pub(crate) struct Take {
    pub(crate) map: HashMap<String, Array>,
    what: &'static str,
}

impl Take {
    fn raw(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        let array = self
            .map
            .remove(name)
            .ok_or_else(|| Error::Other(format!("{} is missing `{name}`", self.what)))?;
        if array.shape() != shape {
            return Err(Error::Other(format!(
                "{} `{name}`: expected {shape:?}, got {:?}",
                self.what,
                array.shape()
            )));
        }
        Ok(array)
    }

    /// A tensor of exactly `dtype` and `shape`, as stored.
    fn array(&mut self, name: &str, dtype: MlxDType, shape: &[usize]) -> Result<Array> {
        let array = self.raw(name, shape)?;
        if array.dtype() != dtype {
            return Err(Error::Other(format!(
                "{} `{name}`: expected {dtype:?}, got {:?}",
                self.what,
                array.dtype()
            )));
        }
        Ok(array)
    }

    /// A floating tensor cast to the family's `F16` execution dtype.
    fn f16(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        let array = self.raw(name, shape)?;
        if !matches!(
            array.dtype(),
            MlxDType::F16 | MlxDType::F32 | MlxDType::BF16
        ) {
            return Err(Error::Other(format!(
                "{} `{name}` is not floating point",
                self.what
            )));
        }
        array.cast(MlxDType::F16)
    }

    fn norm(&mut self, name: &str, state: usize) -> Result<Norm> {
        Ok(Norm {
            weight: self.f16(&format!("{name}.weight"), &[state])?,
            bias: self.f16(&format!("{name}.bias"), &[state])?,
        })
    }

    /// PyTorch-shaped `Conv1d` already stored in MLX `[out, kernel, in]`.
    fn conv(&mut self, name: &str, out: usize, kernel: usize, input: usize) -> Result<Conv> {
        Ok(Conv {
            weight: self.f16(&format!("{name}.weight"), &[out, kernel, input])?,
            bias: self.f16(&format!("{name}.bias"), &[out])?,
        })
    }

    /// One affine projection; `bias` is false for Whisper's key projections.
    fn qlinear(
        &mut self,
        config: &Config,
        name: &str,
        out: usize,
        input: usize,
        bias: bool,
    ) -> Result<QLinear> {
        Ok(QLinear {
            weight: self.array(
                &format!("{name}.weight"),
                MlxDType::U32,
                &[out, config.packed_columns(input)],
            )?,
            scales: self.f16(
                &format!("{name}.scales"),
                &[out, config.scale_columns(input)],
            )?,
            biases: self.f16(
                &format!("{name}.biases"),
                &[out, config.scale_columns(input)],
            )?,
            bias: if bias {
                Some(self.f16(&format!("{name}.bias"), &[out])?)
            } else {
                None
            },
        })
    }

    fn attention(&mut self, config: &Config, prefix: &str, state: usize) -> Result<Attention> {
        Ok(Attention {
            query: self.qlinear(config, &format!("{prefix}.query"), state, state, true)?,
            key: self.qlinear(config, &format!("{prefix}.key"), state, state, false)?,
            value: self.qlinear(config, &format!("{prefix}.value"), state, state, true)?,
            out: self.qlinear(config, &format!("{prefix}.out"), state, state, true)?,
        })
    }

    fn mlp(&mut self, config: &Config, prefix: &str, state: usize, inner: usize) -> Result<Mlp> {
        Ok(Mlp {
            mlp1: self.qlinear(config, &format!("{prefix}.mlp1"), inner, state, true)?,
            mlp2: self.qlinear(config, &format!("{prefix}.mlp2"), state, inner, true)?,
        })
    }

    fn encoder_layer(&mut self, config: &Config, index: usize) -> Result<EncoderLayer> {
        let p = format!("encoder.blocks.{index}");
        let state = config.n_audio_state;
        Ok(EncoderLayer {
            attn_ln: self.norm(&format!("{p}.attn_ln"), state)?,
            attn: self.attention(config, &format!("{p}.attn"), state)?,
            mlp_ln: self.norm(&format!("{p}.mlp_ln"), state)?,
            mlp: self.mlp(config, &p, state, config.audio_mlp())?,
        })
    }

    fn decoder_layer(&mut self, config: &Config, index: usize) -> Result<DecoderLayer> {
        let p = format!("decoder.blocks.{index}");
        let state = config.n_text_state;
        Ok(DecoderLayer {
            attn_ln: self.norm(&format!("{p}.attn_ln"), state)?,
            attn: self.attention(config, &format!("{p}.attn"), state)?,
            cross_attn_ln: self.norm(&format!("{p}.cross_attn_ln"), state)?,
            cross_attn: self.attention(config, &format!("{p}.cross_attn"), state)?,
            mlp_ln: self.norm(&format!("{p}.mlp_ln"), state)?,
            mlp: self.mlp(config, &p, state, config.text_mlp())?,
        })
    }

    /// Remove a stored tensor the family does not use, still checking its shape.
    fn discard(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.raw(name, shape)?;
        Ok(())
    }

    /// Fail when any kept tensor was left unread.
    pub(crate) fn finish(self) -> Result<()> {
        let mut extra: Vec<_> = self.map.into_keys().collect();
        if extra.is_empty() {
            return Ok(());
        }
        extra.sort();
        extra.truncate(8);
        Err(Error::Other(format!(
            "{} has unrecognized tensors: {}",
            self.what,
            extra.join(", ")
        )))
    }
}

impl Weights {
    /// Read `model.safetensors` in `dir` and consume it strictly.
    pub fn load(stream: &Stream, dir: &Path, config: &Config) -> Result<Self> {
        let mut take = Take {
            map: apxinf_mlx::load_safetensors(stream, &[dir.join("model.safetensors")], |_| true)?,
            what: "Whisper model",
        };
        let weights = Self::from_take(&mut take, stream, config)?;
        take.finish()?;
        Ok(weights)
    }

    /// Consume the fields of `take`; the caller runs [`Take::finish`] so a
    /// test can read the checkpoint's tensor kinds before they are taken.
    pub(crate) fn from_take(take: &mut Take, stream: &Stream, config: &Config) -> Result<Self> {
        let conv1 = take.conv("encoder.conv1", config.n_audio_state, 3, config.n_mels)?;
        let conv2 = take.conv("encoder.conv2", config.n_audio_state, 3, config.n_audio_state)?;
        let ln_post = take.norm("encoder.ln_post", config.n_audio_state)?;
        let encoder_layers = (0..config.n_audio_layer)
            .map(|index| take.encoder_layer(config, index))
            .collect::<Result<Vec<_>>>()?;
        let token_embedding =
            take.qlinear(config, "decoder.token_embedding", config.n_vocab, config.n_text_state, false)?;
        let positional_embedding = take.f16(
            "decoder.positional_embedding",
            &[config.n_text_ctx, config.n_text_state],
        )?;
        let ln = take.norm("decoder.ln", config.n_text_state)?;
        let decoder_layers = (0..config.n_text_layer)
            .map(|index| take.decoder_layer(config, index))
            .collect::<Result<Vec<_>>>()?;
        // The word-level alignment heads are stored but unused by this family.
        take.discard("alignment_heads", &[6, 2])?;
        let encoder_sinusoid = sinusoid(stream, config)?;
        Ok(Self {
            conv1,
            conv2,
            ln_post,
            encoder_layers,
            encoder_sinusoid,
            token_embedding,
            positional_embedding,
            ln,
            decoder_layers,
        })
    }
}

/// The encoder's sinusoidal positional embedding, `sin` over the first half of
/// the channels and `cos` over the second, over `n_audio_ctx` positions. The
/// checkpoint does not store it, so it is computed here at load in `F16`.
///
/// This reproduces the reference's own `sinusoids` with MLX ops, in its op order
/// and at its dtypes. `inv_timescales = exp(-increment * arange(channels // 2))`
/// and `scaled_time = arange(length)[:, None] * inv_timescales[None, :]` are
/// float32, because `mx.arange` is float32 by default, and only the final
/// `sin`/`cos` pair is cast to `F16`. Rust's own `exp`/`sin`/`cos` round
/// differently from MLX's kernels, so they are not used here.
fn sinusoid(stream: &Stream, config: &Config) -> Result<Array> {
    let half = config.n_audio_state / 2;
    let log_timescale_increment = (10_000f64).ln() / (half as f64 - 1.0);
    // The Python float meets a float32 `arange`, so MLX rounds it to float32
    // before the product, the same weak promotion this scalar performs.
    let neg_increment = Array::scalar(stream, (-log_timescale_increment) as f32, MlxDType::F32)?;
    let channels = Array::arange(stream, 0.0, half as f32, 1.0, MlxDType::F32)?;
    let inv_timescales = neg_increment.mul(&channels)?.exp()?;
    let positions = Array::arange(stream, 0.0, config.n_audio_ctx as f32, 1.0, MlxDType::F32)?
        .expand_dims(&[1])?;
    let scaled_time = positions.mul(&inv_timescales.expand_dims(&[0])?)?;
    Array::concat(&[&scaled_time.sin()?, &scaled_time.cos()?], 1)?.cast(MlxDType::F16)
}

/// Count the checkpoint's tensors by kind, for the load check to print.
#[cfg(test)]
pub(crate) fn kinds(map: &HashMap<String, Array>) -> Vec<(&'static str, usize)> {
    let packed: std::collections::HashSet<&str> = map
        .iter()
        .filter(|(name, array)| name.ends_with(".weight") && array.dtype() == MlxDType::U32)
        .map(|(name, _)| name.trim_end_matches(".weight"))
        .collect();
    let mut counts = [
        ("packed_weights", 0usize),
        ("scales", 0usize),
        ("packed_biases", 0usize),
        ("linear_bias", 0usize),
        ("plain_f16", 0usize),
        ("index", 0usize),
    ];
    for (name, array) in map {
        let slot = if name.ends_with(".scales") {
            1
        } else if name.ends_with(".biases") {
            2
        } else if name.ends_with(".bias") && packed.contains(name.trim_end_matches(".bias")) {
            3
        } else if array.dtype() == MlxDType::U32 {
            0
        } else if array.dtype() == MlxDType::F16 {
            4
        } else {
            5
        };
        counts[slot].1 += 1;
    }
    counts.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_mlx::MlxBackend;
    use std::path::PathBuf;

    /// The target checkpoint, completed by the running download.
    const CHECKPOINT: &str = "/Users/infini-studio/Research/checkpoints/whisper-large-v3-turbo-4bit";

    #[test]
    fn every_tensor_of_the_target_checkpoint_is_consumed() -> Result<()> {
        let dir = PathBuf::from(CHECKPOINT);
        if !dir.join("model.safetensors").is_file() {
            eprintln!("whisper-large-v3-turbo-4bit not present at {CHECKPOINT}; skipping the load check");
            return Ok(());
        }
        let backend = MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let mut take = Take {
            map: apxinf_mlx::load_safetensors(&stream, &[dir.join("model.safetensors")], |_| true)?,
            what: "Whisper model",
        };
        let total = take.map.len();
        let counts = kinds(&take.map);
        let weights = Weights::from_take(&mut take, &stream, &config)?;
        assert!(take.finish().is_ok(), "checkpoint has unrecognized tensors");
        assert_eq!(weights.encoder_layers.len(), config.n_audio_layer);
        assert_eq!(weights.decoder_layers.len(), config.n_text_layer);
        println!("whisper-large-v3-turbo-4bit: {total} tensors consumed, no unrecognized keys");
        for (kind, count) in counts {
            println!("  {kind}: {count}");
        }
        Ok(())
    }
}
