//! Whisper-large-v3-turbo-4bit geometry.
//!
//! The family admits exactly the checkpoint's own `config.json` values and
//! infers nothing: an unexpected model type, dimension, layer count or
//! quantization recipe fails here, before any weight is read. The mel
//! front-end, encoder, decoder loop and tokenizer are not part of this unit;
//! only the admitted geometry and the strict loader exist yet.
use apxinf_core::{Error, Result};
use serde_json::Value;

pub const N_MELS: usize = 128;
pub const N_AUDIO_CTX: usize = 1500;
pub const N_AUDIO_STATE: usize = 1280;
pub const N_AUDIO_HEAD: usize = 20;
pub const N_AUDIO_LAYER: usize = 32;
pub const N_VOCAB: usize = 51866;
pub const N_TEXT_CTX: usize = 448;
pub const N_TEXT_STATE: usize = 1280;
pub const N_TEXT_HEAD: usize = 20;
pub const N_TEXT_LAYER: usize = 4;

/// Affine quantization shared by every stored projection and the token table.
pub const GROUP_SIZE: usize = 64;
pub const BITS: i32 = 4;

/// 16 kHz mono input, padded or trimmed to the 30 s the encoder positions cover.
pub const SAMPLE_RATE_HZ: u32 = 16_000;
pub const MAX_SECONDS: f32 = 30.0;

/// The admitted geometry, carried to the loader so nothing downstream re-reads
/// `config.json` or derives a dimension from a tensor shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub n_mels: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_vocab: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub group_size: usize,
    pub bits: i32,
}

impl Config {
    /// Attention width per head; the reference applies RoPE over it. Read by
    /// the encoder and decoder unit that lands next.
    #[allow(dead_code)]
    pub fn audio_head_dim(&self) -> usize {
        self.n_audio_state / self.n_audio_head
    }

    /// Read by the encoder and decoder unit that lands next.
    #[allow(dead_code)]
    pub fn text_head_dim(&self) -> usize {
        self.n_text_state / self.n_text_head
    }

    /// Encoder and decoder MLP width (`4 * state`, as the reference fixes it).
    pub fn audio_mlp(&self) -> usize {
        4 * self.n_audio_state
    }

    pub fn text_mlp(&self) -> usize {
        4 * self.n_text_state
    }

    /// Packed `U32` columns for a projection of width `input` (`input / 8` at
    /// 4 bits per value in a 32-bit word).
    pub fn packed_columns(&self, input: usize) -> usize {
        input / (32 / self.bits as usize)
    }

    /// Affine scale/bias columns for a projection of width `input`
    /// (`input / group_size`).
    pub fn scale_columns(&self, input: usize) -> usize {
        input / self.group_size
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let json: Value =
            serde_json::from_str(raw).map_err(|e| Error::Other(format!("parse config.json: {e}")))?;
        expect(&json, "model_type", "whisper".into())?;
        for (path, want) in [
            ("n_mels", N_MELS),
            ("n_audio_ctx", N_AUDIO_CTX),
            ("n_audio_state", N_AUDIO_STATE),
            ("n_audio_head", N_AUDIO_HEAD),
            ("n_audio_layer", N_AUDIO_LAYER),
            ("n_vocab", N_VOCAB),
            ("n_text_ctx", N_TEXT_CTX),
            ("n_text_state", N_TEXT_STATE),
            ("n_text_head", N_TEXT_HEAD),
            ("n_text_layer", N_TEXT_LAYER),
        ] {
            expect(&json, path, want.into())?;
        }
        expect(&json, "quantization.group_size", GROUP_SIZE.into())?;
        expect(&json, "quantization.bits", BITS.into())?;
        Ok(Self {
            n_mels: N_MELS,
            n_audio_ctx: N_AUDIO_CTX,
            n_audio_state: N_AUDIO_STATE,
            n_audio_head: N_AUDIO_HEAD,
            n_audio_layer: N_AUDIO_LAYER,
            n_vocab: N_VOCAB,
            n_text_ctx: N_TEXT_CTX,
            n_text_state: N_TEXT_STATE,
            n_text_head: N_TEXT_HEAD,
            n_text_layer: N_TEXT_LAYER,
            group_size: GROUP_SIZE,
            bits: BITS,
        })
    }
}

fn field<'a>(value: &'a Value, path: &str) -> Result<&'a Value> {
    path.split('.')
        .try_fold(value, |v, key| v.get(key))
        .ok_or_else(|| Error::Other(format!("Whisper config lacks `{path}`")))
}

fn expect(value: &Value, path: &str, want: Value) -> Result<()> {
    let got = field(value, path)?;
    // JSON integers and floats with the same value compare equal here.
    let same = match (got.as_f64(), want.as_f64()) {
        (Some(a), Some(b)) => a == b,
        _ => *got == want,
    };
    if !same {
        return Err(Error::Other(format!(
            "Whisper `{path}` is {got}, but this family supports only {want}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The target checkpoint's `config.json`, verbatim.
    fn config() -> Value {
        json!({
            "n_mels": 128, "n_audio_ctx": 1500, "n_audio_state": 1280, "n_audio_head": 20,
            "n_audio_layer": 32, "n_vocab": 51866, "n_text_ctx": 448, "n_text_state": 1280,
            "n_text_head": 20, "n_text_layer": 4,
            "quantization": {"group_size": 64, "bits": 4}, "model_type": "whisper"
        })
    }

    fn parse(value: &Value) -> Result<Config> {
        Config::from_json(&value.to_string())
    }

    #[test]
    fn the_target_geometry_is_admitted() {
        let config = parse(&config()).unwrap();
        assert_eq!(config.n_audio_layer, 32);
        assert_eq!(config.n_text_layer, 4);
        assert_eq!(config.audio_head_dim(), 64);
        assert_eq!(config.text_head_dim(), 64);
        assert_eq!(config.audio_mlp(), 5120);
        assert_eq!(config.packed_columns(1280), 160);
        assert_eq!(config.scale_columns(1280), 20);
    }

    #[test]
    fn other_geometry_or_recipe_is_rejected() {
        let base = config();
        for (mutate, name) in [
            (Box::new(|v: &mut Value| v["n_mels"] = 80.into()) as Box<dyn Fn(&mut Value)>, "n_mels"),
            (Box::new(|v: &mut Value| v["n_audio_layer"] = 24.into()), "n_audio_layer"),
            (Box::new(|v: &mut Value| v["n_vocab"] = 51865.into()), "n_vocab"),
            (Box::new(|v: &mut Value| v["model_type"] = "whisper-large".into()), "model_type"),
            (Box::new(|v: &mut Value| v["quantization"]["bits"] = 8.into()), "bits"),
            (Box::new(|v: &mut Value| v["quantization"]["group_size"] = 32.into()), "group_size"),
        ] {
            let mut wrong = base.clone();
            mutate(&mut wrong);
            assert!(parse(&wrong).is_err(), "{name} should be rejected");
        }
    }
}
