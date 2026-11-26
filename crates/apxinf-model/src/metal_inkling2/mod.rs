//! Native Inkling-2-Mini (`inkling2_loop`) on Apple Metal.
//!
//! Scaffolded against `doc/adding-a-new-model.md` and `doc/mlx-backend.md` while
//! the EngineTailor Stage-4 optimization campaign completes.

pub mod config;

pub use config::{Config, MAX_CONTEXT};

use crate::{LoadOptions, LoadedModel};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::MlxBackend;
use std::{path::Path, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Nvfp4Mixed,
    Oq4eMtp,
}

impl Variant {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw {
            None | Some("auto") | Some("nvfp4-mixed") => Ok(Self::Nvfp4Mixed),
            Some("oq4e-mtp") => Ok(Self::Oq4eMtp),
            Some(_) => Err(Error::Contract(
                "metal_inkling2 supports only 'nvfp4-mixed' (default) or 'oq4e-mtp'",
            )),
        }
    }
}

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    let _variant = Variant::parse(options.model_variant.as_deref())?;
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("Inkling2 requires the native MLX backend"))?;
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent"))?
    };
    let _config = config::Config::from_json(&std::fs::read_to_string(directory.join("config.json"))?)?;
    Err(Error::Contract(
        "metal_inkling2 native MLX execution is pending Stage-4 weight/kernel landing (see crates/apxinf-model/src/metal_inkling2/README.md)",
    ))
}
