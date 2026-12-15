//! Native MiniCPM5-15B-A2.5B MoE on Apple Metal, with independent family mathematics.
mod config;
mod gguf;
mod math;
mod model;
mod weights;

pub use config::{Config, CONTEXT_CAPACITY};
pub(crate) use model::MiniCpm5Moe;

use crate::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, DType, Device, Error, Result};
use apxinf_mlx::MlxBackend;
use std::{path::Path, sync::Arc};

/// Registry loader. The family owns its weight preparation and request state,
/// so the loader only resolves the device and reads the checkpoint.
pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    admit(options)?;
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("MiniCPM5 MoE requires the native MLX backend"))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    let (config, weights) = if path.extension().is_some_and(|e| e == "gguf") {
        // A llama.cpp `minicpm5_moe` GGUF (plain or LES expert-major packed),
        // dequantized to BF16 tensor by tensor as the weights are mapped.
        let mut source = gguf::GgufSource::open(path)?;
        let config = Config::from_json(&source.config_json()?)?;
        // Default: compute on the K-quant blocks in place. `bf16`/`reference`
        // dequantizes every tensor instead (the parity path; ~30 GB).
        let reference = matches!(options.model_variant.as_deref(), Some("bf16" | "reference"));
        let weights = if reference {
            weights::Weights::load(&config, native.stream(), &mut source)?
        } else {
            let kernels = std::rc::Rc::new(apxinf_mlx::kquant::KQuantKernels::new(native.stream())?);
            let weights = source.load_quantized(&config, native.stream(), kernels)?;
            let (mapped, copied) = source.mapping_stats();
            eprintln!(
                "minicpm5_moe: {:.2} GiB of K-quant weights mapped from the GGUF, {:.2} GiB copied",
                mapped as f64 / (1u64 << 30) as f64,
                copied as f64 / (1u64 << 30) as f64
            );
            weights
        };
        (config, weights)
    } else {
        let directory = if path.is_dir() {
            path
        } else {
            path.parent()
                .ok_or(Error::Contract("checkpoint file has no parent"))?
        };
        let config = Config::from_json(&std::fs::read_to_string(directory.join("config.json"))?)?;
        let (mut map, _) = apxinf_loader::safetensors::load_native_path(path).map_err(Error::Other)?;
        let weights = weights::Weights::load(&config, native.stream(), &mut map)?;
        (config, weights)
    };
    Ok(LoadedModel::text(Box::new(MiniCpm5Moe::new(
        config, weights, native,
    )?)))
}

/// Device-independent option admission. The port serves the BF16 reference
/// path only; every quantization, calibration and asset option is rejected
/// before a checkpoint is opened.
fn admit(options: &LoadOptions) -> Result<()> {
    if !matches!(options.precision, ModelPrecision::Auto | ModelPrecision::Bf16)
        || options.text_weight_dtype.is_some_and(|d| d != DType::BF16)
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.uniform_fp8_scale.is_some()
        || !options.assets.is_empty()
    {
        return Err(Error::Contract(
            "MiniCPM5 MoE MLX requires native checkpoint BF16 and no calibration, tuning or asset options",
        ));
    }
    if options
        .model_variant
        .as_deref()
        .is_some_and(|variant| !matches!(variant, "auto" | "reference" | "bf16"))
    {
        return Err(Error::Contract(
            "MiniCPM5 MoE MLX serves only the BF16 reference path",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    fn options(variant: Option<&str>) -> LoadOptions {
        LoadOptions {
            model_variant: variant.map(str::to_owned),
            ..LoadOptions::default()
        }
    }

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert!(admit(&options(None)).is_ok());
        assert!(admit(&options(Some("auto"))).is_ok());
        assert!(admit(&options(Some("bf16"))).is_ok());
        assert!(admit(&options(Some("reference"))).is_ok());
        assert!(admit(&options(Some("mxfp8"))).is_err());

        let mut tuned = options(None);
        tuned.autotune = true;
        assert!(admit(&tuned).is_err());

        let mut quantized = options(None);
        quantized.precision = ModelPrecision::Fp8;
        assert!(admit(&quantized).is_err());

        let mut with_asset = options(None);
        with_asset.assets.insert("draft".into(), "draft".into());
        assert!(admit(&with_asset).is_err());
    }
}
