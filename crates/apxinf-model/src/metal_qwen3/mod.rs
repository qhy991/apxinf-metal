//! Dense Qwen3 native MLX implementation. No Python model execution.

pub mod config;
mod model;
mod weights;
pub use model::Qwen3Model;

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, DType, Device, Error, Result};
use apxinf_mlx::{MetalDeviceCaps, MlxBackend};
use config::{Qwen3Config, Variant};
use std::{path::Path, sync::Arc};

/// Registry loader; construction retains the exact backend stream selected by AutoModel.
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
        .map_err(|e| Error::Other(format!("cannot read Qwen3 config: {e}")))?;
    let config = Qwen3Config::from_json(&json)?;
    config.validate_checkpoint_scope()?;
    let caps = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .and_then(|mlx| mlx.stream().metal_caps());
    let model = if use_mapped_weights(options, caps) {
        let (tensors, _) = apxinf_loader::safetensors::load_mapped_path(path)
            .map_err(|e| Error::Other(format!("load {}: {e}", path.display())))?;
        Qwen3Model::construct(config, tensors, backend, variant)?
    } else {
        let (tensors, _) =
            crate::storage_loader::load_safetensors_native(path, device, options.storage_kind)?;
        Qwen3Model::construct(config, tensors, backend, variant)?
    };
    Ok(LoadedModel::text(Box::new(model)))
}

fn is_m4(caps: &MetalDeviceCaps) -> bool {
    caps.architecture == "applegpu_g16g" && caps.device_name == "Apple M4"
}

fn use_mapped_weights(options: &LoadOptions, caps: Option<&MetalDeviceCaps>) -> bool {
    // Explicit StorageKind::Auto restores the standard Metal storage selection.
    options.storage_kind.is_none() && caps.is_some_and(is_m4)
}

/// Device-independent option admission, checked before the checkpoint is read.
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
        return Err(Error::Other("Qwen3 MLX requires the original BF16 checkpoint and its family-local variant; CUDA calibration/tuning and synthetic options are unsupported".into()));
    }
    Variant::parse(options.model_variant.as_deref())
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
    fn mapped_weights_require_implicit_storage_on_m4() {
        use apxinf_storage::{StorageKind, DEFAULT_METAL_GEOMETRY};

        let m4 = MetalDeviceCaps::new("Apple M4".into(), "applegpu_g16g".into());
        let mut opts = options(None);
        assert!(use_mapped_weights(&opts, Some(&m4)));
        assert!(!use_mapped_weights(&opts, None));
        for (name, arch) in [
            ("Apple M4 Pro", "applegpu_g16g"),
            ("Apple M4", "applegpu_g16s"),
        ] {
            let other = MetalDeviceCaps::new(name.into(), arch.into());
            assert!(!use_mapped_weights(&opts, Some(&other)));
        }
        for kind in [
            StorageKind::Auto,
            StorageKind::File,
            StorageKind::Metal(DEFAULT_METAL_GEOMETRY),
        ] {
            opts.storage_kind = Some(kind);
            assert!(!use_mapped_weights(&opts, Some(&m4)));
        }
    }

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert_eq!(admit(&options(None)).unwrap(), Variant::MixedW8);
        assert_eq!(admit(&options(Some("auto"))).unwrap(), Variant::MixedW8);
        assert_eq!(
            admit(&options(Some("bf16-compiled"))).unwrap(),
            Variant::Bf16Compiled
        );
        assert_eq!(
            admit(&options(Some("bf16-public"))).unwrap(),
            Variant::Bf16Public
        );
        let packed = admit(&options(Some("bf16-lossless"))).unwrap();
        assert_eq!(packed, Variant::Bf16Lossless);
        assert_eq!(packed.name(), "bf16-lossless");
        assert!(packed.compiled_block());
        let full = admit(&options(Some("bf16-lossless-full"))).unwrap();
        assert_eq!(full, Variant::Bf16LosslessFull);
        assert_eq!(full.name(), "bf16-lossless-full");
        assert!(full.lossless() && full.compiled_block());
        assert_eq!(admit(&options(Some("mixed-w8"))).unwrap(), Variant::MixedW8);
        assert!(admit(&options(Some("dspark"))).is_err());
        let mut with_asset = options(None);
        with_asset.assets.insert("draft".into(), "draft".into());
        assert!(admit(&with_asset).is_err());
        let mut tuned = options(None);
        tuned.autotune = true;
        assert!(admit(&tuned).is_err());
    }
}
