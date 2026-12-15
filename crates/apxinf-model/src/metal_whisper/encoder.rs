//! The audio encoder: `[N_FRAMES, n_mels]` log-mel in, `[1, n_audio_ctx,
//! n_audio_state]` in `F16` out.
//!
//! Two convolutions with the reference's exact GELU, the sinusoidal positions
//! the checkpoint does not store, then 32 blocks of pre-norm attention and a
//! 4-wide MLP, and a final layer norm. The batch axis is the reference's own:
//! its decode path encodes `mel[None]`, so the mel is two-dimensional here and
//! this adds the one leading item every shape below carries. The sinusoid
//! `[n_audio_ctx, n_audio_state]` broadcasts against the batched `[1, n_audio_ctx,
//! n_audio_state]` it meets.
use super::config::Config;
use super::math::gelu;
use super::weights::{Attention, Conv, Norm, Weights};
use apxinf_core::Result;
use apxinf_mlx::{Array, MlxDType, Stream};

/// Encode one log-mel spectrogram into the audio features the decoder
/// cross-attends over.
///
/// `mel` is `[N_FRAMES, n_mels]` in `F16`, the front-end's output. The result is
/// `[1, n_audio_ctx, n_audio_state]` in `F16`.
pub fn encode(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    mel: &Array,
) -> Result<Array> {
    // `mel[None]`: the reference's own batch axis over the two-dimensional
    // spectrogram, behind the convolutions and the sinusoid.
    let mut x = mel.expand_dims(&[0])?;
    x = gelu(stream, &conv(&x, &weights.conv1, 1)?)?;
    x = gelu(stream, &conv(&x, &weights.conv2, 2)?)?;
    x = x.add(&weights.encoder_sinusoid)?;

    for block in &weights.encoder_layers {
        let y = attention(stream, config, &block.attn_ln, &block.attn, &x)?;
        x = x.add(&y)?;
        let mlp = gelu(
            stream,
            &block.mlp.mlp1.apply(&layer_norm(&block.mlp_ln, &x)?)?,
        )?;
        x = x.add(&block.mlp.mlp2.apply(&mlp)?)?;
    }

    layer_norm(&weights.ln_post, &x)
}

/// One convolution and its bias, as `nn.Conv1d.__call__` composes them.
fn conv(x: &Array, conv: &Conv, stride: usize) -> Result<Array> {
    x.conv1d(&conv.weight, stride, 1, 1, 1)?.add(&conv.bias)
}

/// `mx.fast.layer_norm` over the last axis with the stored `F16` weight and
/// bias, at the reference's own `nn.LayerNorm` epsilon.
fn layer_norm(norm: &Norm, x: &Array) -> Result<Array> {
    x.fast_layer_norm(Some(&norm.weight), Some(&norm.bias), 1e-5)
}

/// One `ResidualAttentionBlock` with `xa=None` and `mask=None`: pre-norm
/// self-attention, then the residual MLP.
fn attention(
    stream: &Stream,
    config: &Config,
    attn_ln: &Norm,
    attn: &Attention,
    x: &Array,
) -> Result<Array> {
    let head = config.n_audio_head;
    let dim = config.audio_head_dim();
    // `scale = (n_state // n_head) ** -0.25`: a weak Python scalar, so it is the
    // F16 rounding, applied to q and k separately before the product.
    let scale = Array::scalar(stream, (dim as f64).powf(-0.25) as f32, MlxDType::F16)?;
    let n_batch = x.shape()[0];
    let n_ctx = x.shape()[1];

    let normed = layer_norm(attn_ln, x)?;
    let q = attn
        .query
        .apply(&normed)?
        .reshape(&[n_batch, n_ctx, head, dim])?
        .transpose(&[0, 2, 1, 3])?
        .mul(&scale)?;
    let k = attn
        .key
        .apply(&normed)?
        .reshape(&[n_batch, n_ctx, head, dim])?
        .transpose(&[0, 2, 3, 1])?
        .mul(&scale)?;
    let v = attn
        .value
        .apply(&normed)?
        .reshape(&[n_batch, n_ctx, head, dim])?
        .transpose(&[0, 2, 1, 3])?;

    // `mx.softmax(qk, axis=-1, precise=True)`: the bridge's softmax accumulates
    // in F32 for low-precision input.
    let weights = q.matmul(&k)?.softmax(-1)?;
    let attended = weights
        .matmul(&v)?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[n_batch, n_ctx, head * dim])?;
    attn.out.apply(&attended)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_whisper::{mel, parity};
    use std::path::PathBuf;

    /// `N_FFT / 2 + 1`, the filterbank's frequency rows, as `mel.rs` fixes them.
    const N_FREQS: usize = 201;
    /// The frames the front-end hands the encoder, as `mel.rs` fixes them.
    const N_FRAMES: usize = 3000;
    /// The reference's own output on the clip `s12-whisper-reference-4`, held as
    /// literals so a match cannot come from reading the same file twice.
    const MEL_SHA256: &str = "912da4a92ecc520316673234a546660fe015b251363515025e3d7a728f1f8069";
    const ENCODER_SHA256: &str = "cefb3b9062ced6e7314c34ec28c298622c38c375fd7cb0649eefcb7489571715";

    fn env_path(name: &str) -> Option<PathBuf> {
        std::env::var(name)
            .ok()
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    }

    /// The mel carries no batch axis; this adds exactly one leading item, the
    /// shape the convolutions and the sinusoid then see.
    #[test]
    fn the_batch_axis_is_the_reference_one() -> Result<()> {
        let stream = Stream::cpu()?;
        let mel = Array::from_f32(&stream, &[3000, 128], &vec![0.0; 3000 * 128])?
            .cast(MlxDType::F16)?;
        assert_eq!(mel.shape(), [3000, 128]);
        assert_eq!(mel.expand_dims(&[0])?.shape(), [1, 3000, 128]);
        Ok(())
    }

    /// The GELU helper on the GPU stream, against the reference's own
    /// `nn.gelu` on MLX 0.32.4 float16 inputs. Bit comparison, so the
    /// `-0.0` at a saturating negative is held to the reference's zero too.
    #[test]
    fn the_gelu_helper_is_the_references_exact_erf_form() -> Result<()> {
        let backend = apxinf_mlx::MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let inputs = [-10.0f32, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 10.0];
        let expected = [
            -0.0f32, -0.00439453125, -0.15869140625, -0.154296875, 0.0, 0.345703125, 0.84130859375,
            2.99609375, 10.0,
        ];
        let x = Array::from_f32(&stream, &[inputs.len()], &inputs)?.cast(MlxDType::F16)?;
        let bits = gelu(&stream, &x)?.to_bytes()?;
        for (index, want) in expected.into_iter().enumerate() {
            let want = half::f16::from_f32(want).to_le_bytes();
            assert_eq!(
                bits[2 * index..2 * index + 2],
                want,
                "gelu at input {} differs from the reference",
                inputs[index]
            );
        }
        Ok(())
    }

    /// The whole encoder against the reference's own dump, gated on the four
    /// environment paths. It runs on the GPU stream, because the reference
    /// evaluates on the GPU and the last bit can differ across kernels.
    ///
    /// The front-end's mel is compared here too, and its hash is the gate that
    /// fails while `mel.rs`'s `mel_filterbank` is not bit-exact with the
    /// reference: with the reference's own filterbank in the same frames,
    /// `mel.rs`'s pipeline reproduces `MEL_SHA256` exactly, so the filterbank is
    /// the only stage of the front end that diverges.
    #[test]
    fn encodes_a_reference_clip_like_the_reference() -> Result<()> {
        let (Some(checkpoint), Some(wav), Some(mel_dump), Some(filters_dump)) = (
            env_path("APXINF_WHISPER_CHECKPOINT"),
            env_path("APXINF_WHISPER_PARITY_WAV"),
            env_path("APXINF_WHISPER_REFERENCE_MEL"),
            env_path("APXINF_WHISPER_REFERENCE_FILTERS"),
        ) else {
            eprintln!(
                "whisper encoder parity skipped: set APXINF_WHISPER_CHECKPOINT, \
                 APXINF_WHISPER_PARITY_WAV, APXINF_WHISPER_REFERENCE_MEL and \
                 APXINF_WHISPER_REFERENCE_FILTERS"
            );
            return Ok(());
        };

        let config = Config::from_json(&std::fs::read_to_string(checkpoint.join("config.json"))?)?;
        let backend = apxinf_mlx::MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let weights = Weights::load(&stream, &checkpoint, &config)?;

        // The reference's mel, read back at the clip's own geometry so the two
        // dumps and the WAV describe one input.
        let reference_mel = parity::read_dump(&mel_dump, N_FRAMES, config.n_mels)?;
        println!(
            "reference mel dump {N_FRAMES} x {}: {} values",
            config.n_mels,
            reference_mel.len()
        );

        // Every stage is measured and printed before any assertion, so one run
        // reports the whole chain even though the first hash that diverges is
        // what the asserts below stop on.
        let samples = parity::read_wav(&wav)?;
        let mel = mel::log_mel_spectrogram(&stream, &samples, config.n_mels)?;
        let mel_sha = parity::sha256_f16(&mel)?;
        println!(
            "mel shape {:?} dtype {:?} sha256 {mel_sha} (reference {MEL_SHA256})",
            mel.shape(),
            mel.dtype()
        );

        // The filterbank, transpose-compared: `mel.rs` lays it out
        // `[N_FREQS, n_mels]`, the reference dumps `[n_mels, N_FREQS]`.
        let filterbank = mel::mel_filterbank(&stream, config.n_mels)?.to_f32_vec()?;
        let reference_filters = parity::read_dump(&filters_dump, config.n_mels, N_FREQS)?;
        let mut differing = 0usize;
        let mut max_difference = 0.0f32;
        for bin in 0..N_FREQS {
            for mel_index in 0..config.n_mels {
                let ours = filterbank[bin * config.n_mels + mel_index];
                let reference = reference_filters[mel_index * N_FREQS + bin];
                let difference = (ours - reference).abs();
                if difference != 0.0 {
                    differing += 1;
                }
                max_difference = max_difference.max(difference);
            }
        }
        println!(
            "filterbank {N_FREQS} x {}: {differing} entries differ, max |difference| {max_difference}",
            config.n_mels
        );

        let encoded = encode(&stream, &config, &weights, &mel)?;
        let values = encoded.to_f32_vec()?;
        let min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let encoder_sha = parity::sha256_f16(&encoded)?;
        println!(
            "encoder out shape {:?} dtype {:?} min {min} max {max} mean {mean} sha256 {encoder_sha} (reference {ENCODER_SHA256})",
            encoded.shape(),
            encoded.dtype()
        );

        assert_eq!(mel.shape(), [N_FRAMES, config.n_mels]);
        assert_eq!(mel.dtype(), MlxDType::F16);
        assert_eq!(
            mel_sha, MEL_SHA256,
            "the front-end mel differs from the reference's"
        );
        assert_eq!(
            differing, 0,
            "the filterbank differs from the reference's in {differing} entries, max |difference| {max_difference}"
        );
        assert_eq!(
            encoded.shape(),
            [1, config.n_audio_ctx, config.n_audio_state]
        );
        assert_eq!(encoded.dtype(), MlxDType::F16);
        assert_eq!(
            encoder_sha, ENCODER_SHA256,
            "the encoder output differs from the reference's"
        );
        Ok(())
    }
}
