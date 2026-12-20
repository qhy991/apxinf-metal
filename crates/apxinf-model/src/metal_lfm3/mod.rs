//! LFM3-1.7B native MLX implementation: no external engine, no Python runtime.
//!
//! LFM3 is a hybrid checkpoint: 13 gated width-7 short-conv layers, 6 unbounded
//! attention layers and 5 sliding-window (256) attention layers, with sandwich
//! RMSNorm, a per-head sigmoid attention gate and two independent partial-RoPE
//! parameter sets. See `README.md` for the supported contract and scope.

pub mod config;
mod model;
mod weights;
pub use model::Lfm3Model;

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, DType, Device, Error, Result};
use config::Lfm3Config;
use std::{path::Path, sync::Arc};

/// Registry loader; construction retains the exact backend stream chosen by AutoModel.
pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) || backend.device() != device {
        return Err(Error::UnsupportedDevice(device));
    }
    let variant = admit(options)?;
    let json = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| Error::Other(format!("cannot read LFM3 config: {e}")))?;
    let config = Lfm3Config::from_json(&json)?;
    config.validate_checkpoint_scope()?;
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(path).map_err(Error::Other)?;
    Ok(LoadedModel::text(Box::new(Lfm3Model::new_with_variant(
        config, tensors, backend, variant,
    )?)))
}

/// Render ChatML through the assistant newline. The checkpoint template adds
/// a thinking prefix even with thinking disabled. Here the model emits `<think>`.
pub fn lane_chat_prompt(messages: &[serde_json::Value]) -> Result<String> {
    const IM_START: &str = "<|im_start|>";
    const IM_END: &str = "<|im_end|>";
    let mut text = String::from("<|startoftext|>");
    let mut saw_user = false;
    for message in messages {
        let role = message
            .get("role")
            .and_then(|value| value.as_str())
            .ok_or_else(|| Error::Other("LFM3 lane ChatML: every message needs a role".into()))?;
        let content = match message.get("content") {
            Some(serde_json::Value::String(text)) => text.as_str(),
            None => "",
            Some(_) => {
                return Err(Error::Other(
                    "LFM3 lane ChatML: message content must be a string".into(),
                ))
            }
        };
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(Error::Other(format!(
                "LFM3 lane ChatML: role `{role}` is unsupported (system, user, assistant)"
            )));
        }
        saw_user |= role == "user";
        text.push_str(IM_START);
        text.push_str(role);
        text.push('\n');
        text.push_str(content);
        text.push_str(IM_END);
        text.push('\n');
    }
    if !saw_user {
        return Err(Error::Other(
            "LFM3 lane ChatML: the conversation needs a user turn".into(),
        ));
    }
    text.push_str(IM_START);
    text.push_str("assistant\n");
    Ok(text)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Eager,
    Pipelined,
}

const EAGER: &str = "bf16-eager";
const PIPELINED: &str = "bf16-pipelined";

impl Variant {
    fn name(self) -> &'static str {
        match self {
            Self::Eager => EAGER,
            Self::Pipelined => PIPELINED,
        }
    }
}

fn admit(options: &LoadOptions) -> Result<Variant> {
    if options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.autotune
        || !matches!(
            options.precision,
            ModelPrecision::Auto | ModelPrecision::Bf16
        )
        || options
            .text_weight_dtype
            .is_some_and(|dtype| dtype != DType::BF16)
    {
        return Err(Error::Other(
            "metal_lfm3 requires the original BF16 checkpoint. CUDA calibration/tuning, FP8 and synthetic options are unsupported".into(),
        ));
    }
    match options.model_variant.as_deref().unwrap_or("auto") {
        "auto" | EAGER => Ok(Variant::Eager),
        PIPELINED => Ok(Variant::Pipelined),
        other => Err(Error::Other(format!(
            "unsupported LFM3 MLX variant `{other}`. Choose auto, {EAGER} or {PIPELINED}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(variant: Option<&str>) -> LoadOptions {
        LoadOptions {
            model_variant: variant.map(str::to_owned),
            ..LoadOptions::default()
        }
    }

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        for value in [None, Some("auto"), Some("bf16-eager")] {
            assert_eq!(admit(&options(value)).unwrap(), Variant::Eager);
        }
        let variant = admit(&options(Some("bf16-pipelined"))).unwrap();
        assert_eq!(variant, Variant::Pipelined);
        assert_eq!(variant.name(), "bf16-pipelined");
        assert!(admit(&options(Some("mixed-w8"))).is_err());
        let mut with_asset = options(None);
        with_asset.assets.insert("draft".into(), "draft".into());
        assert!(admit(&with_asset).is_err());
        let mut tuned = options(None);
        tuned.autotune = true;
        assert!(admit(&tuned).is_err());
        let mut fp32 = options(None);
        fp32.text_weight_dtype = Some(DType::F32);
        assert!(admit(&fp32).is_err());
    }
}
