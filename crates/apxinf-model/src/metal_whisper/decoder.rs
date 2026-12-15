//! The text decoder and the greedy loop the family transcribes with.
//!
//! Four pre-norm blocks: self-attention under the reference's additive causal
//! mask, cross-attention over the encoder's audio features, and a 4-wide MLP.
//! The output projection is the token table itself, so the logits are the
//! quantized `as_linear` over the whole vocabulary.
//!
//! The loop follows the reference's own decoding task: a detection pass writes
//! the language token into the prompt, the blank tokens are suppressed at the
//! first sampled step only, the family's suppress list applies at every step,
//! the next token is an argmax, and the run stops at `eot` or at the reference's
//! `n_text_ctx / 2` cap. The 448-token context is never reached, because that
//! cap holds at 224 sampled tokens after a prompt of four.
//!
//! Two paths exist here because the reference has both: a whole-prompt pass with
//! no cache, which is what its language detection and a parity check read, and
//! one-row steps against the growing self-attention cache, which is what the
//! loop runs. The cached path concatenates key and value rows exactly where the
//! reference's cache does, in its head layout, so the arithmetic is the same op
//! for op rather than merely the same in exact arithmetic.
//!
//! Scalars follow the reference's own typing: a Python float against an `F16`
//! tensor is converted to `F16` first, so the attention scale is the
//! half-precision rounding of `(head_dim ** -0.25)` and the GELU takes the
//! half-precision rounding of `1 / sqrt(2)`, which [`gelu`] holds. An `F32`
//! scalar would promote the tensor instead.
use super::config::Config;
use super::math::gelu;
use super::tokenizer::Tokenizer;
use super::weights::{DecoderLayer, Norm, Weights};
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, Stream};

/// `nn.LayerNorm`'s default epsilon, shared by every norm in the checkpoint.
const LAYER_NORM_EPSILON: f32 = 1e-5;
/// The reference writes `(row < column) * -1e9` above the causal diagonal, and
/// that product overflows `F16` to negative infinity; where it does not bite it
/// leaves a zero, of either sign, and adding a zero is the same sum. This builds
/// the corner directly rather than reproducing the overflow.
const ABOVE_DIAGONAL: f32 = f32::NEG_INFINITY;

/// What the greedy loop produced.
pub struct Decode {
    /// The ids sampled after the prompt, up to but excluding `eot`.
    pub token_ids: Vec<u32>,
    /// True when the run stopped at `eot` rather than at the length cap.
    pub complete: bool,
}

/// The encoder's features as the decoder consumes them: one key/value pair per
/// block, projected once and reused by every step.
pub struct Cross {
    pairs: Vec<(Array, Array)>,
}

impl Cross {
    /// Project the audio features through every block's cross-attention keys
    /// and values, in the head layout the attention reads.
    pub fn new(config: &Config, weights: &Weights, features: &Array) -> Result<Self> {
        let heads = config.n_text_head;
        let dim = config.text_head_dim();
        let expected = [1, config.n_audio_ctx, config.n_text_state];
        if features.shape() != expected {
            return Err(Error::Other(format!(
                "Whisper audio features are {:?}, expected {expected:?}",
                features.shape()
            )));
        }
        let mut pairs = Vec::with_capacity(weights.decoder_layers.len());
        for layer in &weights.decoder_layers {
            let keys = layer.cross_attn.key.apply(features)?;
            let values = layer.cross_attn.value.apply(features)?;
            pairs.push((
                head_layout(&keys, config.n_audio_ctx, heads, dim)?,
                head_layout(&values, config.n_audio_ctx, heads, dim)?,
            ));
        }
        Ok(Self { pairs })
    }
}

/// The family's own whole-prompt pass with no cache: the logits of every prompt
/// position, `[1, n, n_vocab]` in `F16`. No logit filter runs here.
pub fn logits(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    tokens: &[u32],
    cross: &Cross,
) -> Result<Array> {
    let mut cache = vec![None; weights.decoder_layers.len()];
    forward(stream, config, weights, cross, tokens, 0, &mut cache)
}

/// The detection pass: the language the model hears, from the logits of a bare
/// `sot` token restricted to the language ids.
pub fn detect_language(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    tokenizer: &Tokenizer,
    cross: &Cross,
) -> Result<u32> {
    let special = tokenizer.special();
    let logits = logits(stream, config, weights, &[special.sot], cross)?;
    let row = logits.cast(MlxDType::F32)?;
    let mut data = vec![f32::NEG_INFINITY; config.n_vocab];
    for (_, id) in tokenizer.languages() {
        data[*id as usize] = 0.0;
    }
    let mask = Array::from_f32(stream, &[1, 1, config.n_vocab], &data)?;
    row.add(&mask)?.argmax(-1)?.to_u32_scalar()
}

/// The greedy loop, from the language token to `eot`.
///
/// `language` is the caller's hint token, or `None` to let the detection pass
/// choose it, which is the reference's behaviour when its options carry no
/// language.
pub fn transcribe(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    tokenizer: &Tokenizer,
    features: &Array,
    language: Option<u32>,
) -> Result<Decode> {
    let cross = Cross::new(config, weights, features)?;
    let language = match language {
        Some(token) => token,
        None => detect_language(stream, config, weights, tokenizer, &cross)?,
    };
    let special = tokenizer.special();
    let mut ids = vec![
        special.sot,
        language,
        special.transcribe,
        special.no_timestamps,
    ];
    let suppress = suppressed_row(stream, config.n_vocab, tokenizer.suppressed())?;
    let blank = suppressed_row(stream, config.n_vocab, tokenizer.blank())?;
    let mut cache = vec![None; weights.decoder_layers.len()];
    let mut complete = false;
    // One step for the prompt, then one step per sampled token, up to the cap.
    for step in 0..config.n_text_ctx / 2 {
        let prompt = step == 0;
        let input = if prompt {
            ids.clone()
        } else {
            vec![*ids.last().expect("the prompt is never empty")]
        };
        let past = ids.len() - input.len();
        let rows = forward(stream, config, weights, &cross, &input, past, &mut cache)?;
        let last = rows.slice_axis(1, input.len() - 1, input.len())?.cast(MlxDType::F32)?;
        let last = if prompt { last.add(&blank)? } else { last };
        let sampled = last.add(&suppress)?.argmax(-1)?.to_u32_scalar()?;
        // The reference forces `eot` once `eot` has been fed, so a run cannot
        // restart after it ends.
        let next = if ids[ids.len() - 1] == special.eot {
            special.eot
        } else {
            sampled
        };
        ids.push(next);
        complete = next == special.eot;
        if complete {
            break;
        }
    }
    let sampled: Vec<u32> = ids[4..]
        .iter()
        .take_while(|id| **id != special.eot)
        .copied()
        .collect();
    Ok(Decode {
        token_ids: sampled,
        complete,
    })
}

/// One pass over `tokens` at position `past`, appending this pass's key and
/// value rows to `cache`, and returning the logits of every position.
///
/// The mask covers the pass's own rows, which is the corner the reference slices
/// (`mask[:n_ctx, :n_ctx]`), and the single-row pass of the loop adds a zero
/// mask there, so it is left out.
fn forward(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    cross: &Cross,
    tokens: &[u32],
    past: usize,
    cache: &mut [Option<(Array, Array)>],
) -> Result<Array> {
    let rows = tokens.len();
    let mut x = embed(stream, config, weights, tokens, past)?;
    let mask = if rows > 1 {
        Some(mask(stream, rows)?)
    } else {
        None
    };
    for (index, layer) in weights.decoder_layers.iter().enumerate() {
        x = block(stream, config, layer, &x, &mut cache[index], &cross.pairs[index], mask.as_ref())?;
    }
    layer_norm(&x, &weights.ln).and_then(|x| weights.token_embedding.apply(&x))
}

/// The token rows plus their stored positional rows, `[1, n, n_text_state]`.
fn embed(
    stream: &Stream,
    config: &Config,
    weights: &Weights,
    tokens: &[u32],
    past: usize,
) -> Result<Array> {
    let indices: Vec<i32> = tokens.iter().map(|id| *id as i32).collect();
    let indices = Array::from_i32(stream, &[tokens.len()], &indices)?;
    let rows = weights.token_embedding.take_rows(&indices)?;
    let positions = weights.positional_embedding.slice_axis(0, past, past + tokens.len())?;
    rows.add(&positions)?.reshape(&[1, tokens.len(), config.n_text_state])
}

/// One decoder block: self-attention against `cache` and the causal mask,
/// cross-attention against the block's audio pair, then the MLP. The reference's
/// residuals are additions of the block's output to its input.
fn block(
    stream: &Stream,
    config: &Config,
    layer: &DecoderLayer,
    x: &Array,
    cache: &mut Option<(Array, Array)>,
    cross: &(Array, Array),
    mask: Option<&Array>,
) -> Result<Array> {
    let lambda = head_scale(stream, config.text_head_dim())?;
    let rows = x.shape()[1];
    let normed = layer_norm(x, &layer.attn_ln)?;
    let query = head_layout(&layer.attn.query.apply(&normed)?, rows, config.n_text_head, config.text_head_dim())?;
    let keys = head_layout(&layer.attn.key.apply(&normed)?, rows, config.n_text_head, config.text_head_dim())?;
    let values = head_layout(&layer.attn.value.apply(&normed)?, rows, config.n_text_head, config.text_head_dim())?;
    let (keys, values) = match cache.take() {
        Some((past_keys, past_values)) => (
            Array::concat(&[&past_keys, &keys], 2)?,
            Array::concat(&[&past_values, &values], 2)?,
        ),
        None => (keys, values),
    };
    let attended = attend(&query, &keys, &values, mask, &lambda)?;
    let x = x.add(&layer.attn.out.apply(&attended)?)?;
    *cache = Some((keys, values));

    let cross_query = head_layout(
        &layer.cross_attn.query.apply(&layer_norm(&x, &layer.cross_attn_ln)?)?,
        rows, config.n_text_head, config.text_head_dim(),
    )?;
    let attended = attend(&cross_query, &cross.0, &cross.1, None, &lambda)?;
    let x = x.add(&layer.cross_attn.out.apply(&attended)?)?;

    let normed = layer_norm(&x, &layer.mlp_ln)?;
    let hidden = gelu(stream, &layer.mlp.mlp1.apply(&normed)?)?;
    x.add(&layer.mlp.mlp2.apply(&hidden)?)
}

/// `(q * lambda) @ (k * lambda)`, softmaxed, then averaged into the value rows:
/// the reference's `qkv_attention`, which splits `1 / sqrt(d_head)` over the
/// query and the key instead of handing one scale to an attention op.
///
/// The key arrives in the same row-major head layout as the value, so it is
/// transposed here for the dot product, exactly as the reference does.
///
/// `mask` is `None` for a single-row pass, whose mask entries are all zero.
fn attend(
    query: &Array,
    keys: &Array,
    values: &Array,
    mask: Option<&Array>,
    lambda: &Array,
) -> Result<Array> {
    let keys = keys.transpose(&[0, 1, 3, 2])?;
    let scaled = query.mul(lambda)?.matmul(&keys.mul(lambda)?)?;
    let logits = match mask {
        Some(mask) => scaled.add(mask)?,
        None => scaled,
    };
    let weights = logits.softmax(-1)?;
    let out = weights.matmul(values)?;
    let shape = out.shape().to_vec();
    out.transpose(&[0, 2, 1, 3])?
        .reshape(&[shape[0], shape[2], shape[1] * shape[3]])
}

/// A projection's `[1, rows, state]` result in the reference's head layout,
/// `[1, heads, rows, dim]`: the rows keep their order and the head axis moves
/// behind the batch axis.
fn head_layout(projected: &Array, rows: usize, heads: usize, dim: usize) -> Result<Array> {
    projected.reshape(&[1, rows, heads, dim])?.transpose(&[0, 2, 1, 3])
}

fn layer_norm(x: &Array, norm: &Norm) -> Result<Array> {
    x.fast_layer_norm(Some(&norm.weight), Some(&norm.bias), LAYER_NORM_EPSILON)
}

/// `(head_dim) ** -0.25` at the half-precision the reference's own scalar ends
/// up at once it meets an `F16` tensor.
fn head_scale(stream: &Stream, head_dim: usize) -> Result<Array> {
    Array::scalar(stream, (head_dim as f64).powf(-0.25) as f32, MlxDType::F16)
}

/// An `F32` row of zeroes with negative infinity at `ids`, added to the logits
/// to keep them from being sampled.
fn suppressed_row(stream: &Stream, n_vocab: usize, ids: &[u32]) -> Result<Array> {
    let mut data = vec![0.0f32; n_vocab];
    for id in ids {
        data[*id as usize] = f32::NEG_INFINITY;
    }
    Array::from_f32(stream, &[n_vocab], &data)
}

/// The additive causal mask, `[length, length]` in `F16`.
pub(crate) fn mask(stream: &Stream, length: usize) -> Result<Array> {
    let mut data = vec![0.0f32; length * length];
    for row in 0..length {
        for column in row + 1..length {
            data[row * length + column] = ABOVE_DIAGONAL;
        }
    }
    Array::from_f32(stream, &[length, length], &data)?.cast(MlxDType::F16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_whisper::config::Config;
    use crate::metal_whisper::encoder;
    use crate::metal_whisper::parity;
    use crate::metal_whisper::weights::Weights;
    use apxinf_mlx::MlxBackend;
    use std::path::PathBuf;

    /// The whole decode, stage by stage, against the reference's own ladder, so
    /// the hash that fails names the stage instead of leaving it to be inferred.
    ///
    /// The input is the reference's own mel at the exact `F16` bytes its encoder
    /// read, and every hash below is a literal from the reference's run: the
    /// ladder was checked against that run by reproducing the logits it printed
    /// for these four tokens.
    ///
    /// The shapes are `[1, 4, 1280]` throughout except the two the reference
    /// keeps two-dimensional, and the token rows are hashed before the reshape
    /// because a reshape does not move a byte.
    #[test]
    fn the_decode_ladder_matches_the_reference_stage_by_stage() -> Result<()> {
        let (Some(dir), Some(mel_bytes)) = (
            env_path("APXINF_WHISPER_CHECKPOINT"),
            env_path("APXINF_WHISPER_REFERENCE_MEL16"),
        ) else {
            println!(
                "whisper decode ladder skipped: set APXINF_WHISPER_CHECKPOINT and \
                 APXINF_WHISPER_REFERENCE_MEL16"
            );
            return Ok(());
        };
        const N_FRAMES: usize = 3000;
        let backend = MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let weights = Weights::load(&stream, &dir, &config)?;
        let values = parity::read_mel_f16(&mel_bytes, N_FRAMES, config.n_mels)?;
        let mel = Array::from_f32(&stream, &[N_FRAMES, config.n_mels], &values)?
            .cast(MlxDType::F16)?;
        let features = encoder::encode(&stream, &config, &weights, &mel)?;
        let cross = Cross::new(&config, &weights, &features)?;

        let tokens = [50_258u32, 50_259, 50_360, 50_364];
        let indices =
            Array::from_i32(&stream, &[tokens.len()], &[50_258i32, 50_259, 50_360, 50_364])?;
        let rows = weights.token_embedding.take_rows(&indices)?;
        expect(
            "token embedding",
            &parity::sha256_f16(&rows)?,
            "7ba97acd1e916c4d95f58f3a8db960727bef7fe66b3e11b3424c42e4cc10f2d8",
        );
        let positions = weights
            .positional_embedding
            .slice_axis(0, 0, tokens.len())?;
        expect(
            "positional",
            &parity::sha256_f16(&positions)?,
            "bacd8566c8978c5b7529e02c2c688150fab456321fa8668ffd7f1ba74e9c6790",
        );
        let mut x = rows
            .add(&positions)?
            .reshape(&[1, tokens.len(), config.n_text_state])?;
        expect(
            "plus positional",
            &parity::sha256_f16(&x)?,
            "d5597e708a314b7b0f9514ecfe03e7df99311b3f450116e7180b63889b7dd246",
        );

        let mask = mask(&stream, tokens.len())?;
        let mut cache = vec![None; weights.decoder_layers.len()];

        // Block 0 part by part, because one hash for the whole block cannot say
        // which of its three parts moved. The reference wrote the same walk into
        // `s12-whisper-reference-10-stages.txt`, and it compared that walk to its
        // own ladder before either hash was read, so the pieces below belong to
        // the block whose hash the ladder reports.
        let layer = &weights.decoder_layers[0];
        let rows = tokens.len();
        let heads = config.n_text_head;
        let dim = config.text_head_dim();
        let lambda = head_scale(&stream, dim)?;
        let normed = layer_norm(&x, &layer.attn_ln)?;
        expect(
            "attn ln",
            &parity::sha256_f16(&normed)?,
            "5ffec03c8c785d6730df23912727d922226ba82f3d416d0f7a290f0f0eeeac40",
        );
        let query = layer.attn.query.apply(&normed)?;
        expect(
            "self q",
            &parity::sha256_f16(&query)?,
            "dfcae0db72f7342747542f13d8c139d5d035cd7b9b6bbc7f5cc552a8bb1d3532",
        );
        let keys = layer.attn.key.apply(&normed)?;
        expect(
            "self k",
            &parity::sha256_f16(&keys)?,
            "1fb777bfcc148a4f50c68818690eca1061e5d8feb8f4ebc0d3969796f2148b13",
        );
        let values = layer.attn.value.apply(&normed)?;
        expect(
            "self v",
            &parity::sha256_f16(&values)?,
            "02ac9754dfa8af0fc4815492789b141cf68ce2296e514a60b308a5e47a908be7",
        );
        let attended = attend(
            &head_layout(&query, rows, heads, dim)?,
            &head_layout(&keys, rows, heads, dim)?,
            &head_layout(&values, rows, heads, dim)?,
            Some(&mask),
            &lambda,
        )?;
        expect(
            "self wv",
            &parity::sha256_f16(&attended)?,
            "273770675338e5cff236a96ad48c429644ca14c97089fdddbea36bee4048723d",
        );
        let self_out = layer.attn.out.apply(&attended)?;
        expect(
            "self out",
            &parity::sha256_f16(&self_out)?,
            "e9e3ff902d5c29552cd7f7b80cec66f95f9764310bdc21c1948d46264b1226ee",
        );
        x = x.add(&self_out)?;
        expect(
            "after self",
            &parity::sha256_f16(&x)?,
            "789492773a54a597f572bd6d00e5fd49c3525d02203a52c76bc75bbb83ae80c7",
        );
        let cross_query =
            layer
                .cross_attn
                .query
                .apply(&layer_norm(&x, &layer.cross_attn_ln)?)?;
        expect(
            "cross q",
            &parity::sha256_f16(&cross_query)?,
            "a3356decd7970f0a8b35af18dc9c2a7f62e26ae00903fc615ba301eff8adc1f2",
        );
        expect(
            "cross k",
            &parity::sha256_f16(&unnotched(&cross.pairs[0].0, config.n_audio_ctx, heads, dim)?)?,
            "e73c482297383b40dfc0e8106d52d1aaa4e6abdc4804002307d3361826cb444c",
        );
        expect(
            "cross v",
            &parity::sha256_f16(&unnotched(&cross.pairs[0].1, config.n_audio_ctx, heads, dim)?)?,
            "5ffc18f4b5cbb6e133373987f0d483d92c79134ddccfca2b4ff546adef814576",
        );
        let cross_attended = attend(
            &head_layout(&cross_query, rows, heads, dim)?,
            &cross.pairs[0].0,
            &cross.pairs[0].1,
            None,
            &lambda,
        )?;
        expect(
            "cross wv",
            &parity::sha256_f16(&cross_attended)?,
            "318b279e6d9bc59ef471ab78a7500a6450c9b348b06b40e855f9026c700ed0c8",
        );
        let cross_out = layer.cross_attn.out.apply(&cross_attended)?;
        expect(
            "cross out",
            &parity::sha256_f16(&cross_out)?,
            "0fa7187bf052ee658716ed8aba70ae7908852a892eb11a7972258d78a2aa131a",
        );
        x = x.add(&cross_out)?;
        expect(
            "after cross",
            &parity::sha256_f16(&x)?,
            "10094140196b32c7194c8790905b5cd3e69023b4392bfc09b09cfe1b058b8171",
        );
        let mlp_normed = layer_norm(&x, &layer.mlp_ln)?;
        expect(
            "mlp ln",
            &parity::sha256_f16(&mlp_normed)?,
            "4aea58b11ca98f8943bb40872ff0d5220ad19954cdfb1d422c565c92efd6bb40",
        );
        let hidden = layer.mlp.mlp1.apply(&mlp_normed)?;
        expect(
            "mlp1",
            &parity::sha256_f16(&hidden)?,
            "02cfbbbc6cf3f3ecc12d16dd7e338c1b1a4745beb041e7272f6c2b6509555ff3",
        );
        let activated = gelu(&stream, &hidden)?;
        expect(
            "mlp gelu",
            &parity::sha256_f16(&activated)?,
            "18de9aa5b99ab2105fbeee099cbe7bac7c1efe7a65e311ce916f64b5e19de642",
        );
        let projected = layer.mlp.mlp2.apply(&activated)?;
        expect(
            "mlp2",
            &parity::sha256_f16(&projected)?,
            "8feb97b68ead3bae7053e8d14e36d49d9f67ef5cd819fa1e7848e476f91a21f5",
        );
        x = x.add(&projected)?;
        expect(
            "block 0",
            &parity::sha256_f16(&x)?,
            "765e6aeda4f2d401d75f35e42f52a8558d2f19b46a8fb8206aff33396cee98a2",
        );

        let blocks = [
            "de7dee6b6bff5511e48d83c37a6aa498d1d86ef99ce489b3f31dbbec27f342cc",
            "40cd7d01bbaa61f280d8c9965c06ea1ef69878cee7a25170da420b20bd24d64c",
            "f9bccad91b9f239be58c3f7e9731ee6c148ea4ac44d97f43d3761cebec5a41f5",
        ];
        for (index, layer) in weights.decoder_layers.iter().enumerate().skip(1) {
            x = block(
                &stream,
                &config,
                layer,
                &x,
                &mut cache[index],
                &cross.pairs[index],
                Some(&mask),
            )?;
            expect(
                &format!("decoder block {index}"),
                &parity::sha256_f16(&x)?,
                blocks[index - 1],
            );
        }
        let normed = layer_norm(&x, &weights.ln)?;
        expect(
            "decoder ln",
            &parity::sha256_f16(&normed)?,
            "4a6d53cf2dd8ac1425e3a4dcf5e48bb6ba271a6f60acd1385561b1df23e7c67b",
        );
        let logits = weights.token_embedding.apply(&normed)?;
        expect(
            "logits",
            &parity::sha256_f16(&logits)?,
            "ac6a48a76d9ebf747a2257fc9081bf5748b50543da1949874f5fc960cc579714",
        );
        Ok(())
    }

    /// Print one stage's hash and hold it to the reference's, so the walk stops
    /// at the stage that differs rather than at the end of the chain.
    fn expect(name: &str, got: &str, want: &str) {
        println!("{name:<16}\t{got}");
        assert_eq!(got, want, "the decode's `{name}` differs from the reference");
    }

    /// A cross-attention pair's head layout back in the reference's own
    /// `[1, rows, n_state]`: `transpose` then `reshape`, which moves no value.
    fn unnotched(pair: &Array, rows: usize, heads: usize, dim: usize) -> Result<Array> {
        pair.transpose(&[0, 2, 1, 3])?.reshape(&[1, rows, heads * dim])
    }

    fn env_path(name: &str) -> Option<PathBuf> {
        std::env::var_os(name).map(PathBuf::from)
    }
}
