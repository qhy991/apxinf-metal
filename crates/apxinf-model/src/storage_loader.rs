//! Model-layer checkpoint loading routed through [`apxinf_core::StorageBackend`].
//!
//! Keeps `apxinf-model` decoupled from any concrete I/O engine (`apxinf-io` or
//! `memmap2`) by selecting and opening storage backends through
//! `apxinf-storage` and feeding them into `apxinf-loader`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Device, Error, Result, StorageBackend, Tensor};
use apxinf_storage::{open_storage, StorageKind};

/// Resolve the default [`StorageKind`] for a target [`Device`] when the caller
/// has not supplied an explicit override in [`crate::LoadOptions`].
pub fn default_storage_kind_for(device: Device) -> StorageKind {
    match device {
        Device::Metal(_) => StorageKind::Auto,
        _ => StorageKind::File,
    }
}

/// Open a single shard or weight file using the selected [`StorageKind`].
pub fn open_checkpoint_storage(
    path: &Path,
    device: Device,
    kind_override: Option<StorageKind>,
) -> Result<Arc<dyn StorageBackend>> {
    let kind = kind_override.unwrap_or_else(|| default_storage_kind_for(device));
    open_storage(path, kind)
        .map_err(|e| Error::Other(format!("open storage {}: {e}", path.display())))
}

/// Load a SafeTensors checkpoint (single file, index, or directory) through
/// [`StorageBackend`] rather than direct `memmap2` or `apxinf-io` calls.
pub fn load_safetensors_native(
    path: &Path,
    device: Device,
    kind_override: Option<StorageKind>,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>)> {
    let kind = kind_override.unwrap_or_else(|| default_storage_kind_for(device));
    apxinf_loader::safetensors::load_native_path_with_storage(path, |shard| {
        open_storage(shard, kind)
    })
    .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))
}

/// Load a single SafeTensors shard directly from a caller-provided
/// [`StorageBackend`] trait object (for example a pre-configured
/// `MetalStorageBackend` or mock backend in tests).
pub fn load_safetensors_from_backend(
    backend: &dyn StorageBackend,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>)> {
    apxinf_loader::safetensors::load_native_from_storage(backend).map_err(Error::Other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_core::DType;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn make_f32_safetensors(name: &str, values: &[f32]) -> Vec<u8> {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let header = format!(
            r#"{{"{name}": {{"dtype": "F32", "shape": [{}], "data_offsets": [0, {}]}}}}"#,
            values.len(),
            data.len()
        );
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn load_safetensors_native_routes_through_storage_backend() {
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&make_f32_safetensors("w", &[1.0, 2.0, 3.0]))
            .unwrap();
        tmp.flush().unwrap();

        let (tensors, _) = load_safetensors_native(tmp.path(), Device::Cpu, None).unwrap();
        assert_eq!(tensors["w"].dtype(), DType::F32);
        assert_eq!(tensors["w"].as_f32().unwrap(), &[1.0, 2.0, 3.0]);

        let backend = open_checkpoint_storage(tmp.path(), Device::Cpu, None).unwrap();
        let (tensors2, _) = load_safetensors_from_backend(&*backend).unwrap();
        assert_eq!(tensors2["w"].as_f32().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[cfg(all(feature = "metal-storage", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_device_loads_checkpoint_via_metal_storage_backend() {
        let mut tmp = NamedTempFile::new().unwrap();
        let vals: Vec<f32> = (0..256).map(|i| i as f32 * 0.5).collect();
        tmp.write_all(&make_f32_safetensors("embed.weight", &vals))
            .unwrap();
        tmp.flush().unwrap();

        let (tensors, _) = load_safetensors_native(
            tmp.path(),
            Device::Metal(0),
            Some(StorageKind::Metal(apxinf_storage::DEFAULT_METAL_GEOMETRY)),
        )
        .unwrap();
        assert_eq!(tensors["embed.weight"].as_f32().unwrap(), &vals[..]);
    }
}
