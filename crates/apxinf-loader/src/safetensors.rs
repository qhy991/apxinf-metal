//! SafeTensors format loader.
//!
//! Format spec:
//!   [8 bytes LE u64] header_size
//!   [header_size bytes] JSON metadata
//!   [rest of file] raw tensor data
//!
//! JSON header maps tensor name → { "dtype", "shape", "data_offsets": [start, end] }
//! Offsets are relative to the start of the data section (after the header).

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use bytemuck;
use apxinf_core::{DType, Device, Shape, StorageBackend, StorageError, Tensor};
use apxinf_storage::FileStorageBackend;

use crate::config::ModelConfig;

/// A raw tensor entry from the SafeTensors JSON header.
#[derive(Debug, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Load a SafeTensors file. Returns all tensors on CPU.
///
/// **BF16 tensors are upcast to F32 at load time.** This is the legacy path
/// used by TinyLlama (fp32 workspace). For the bf16 CUDA path (Qwen3-VL,
/// TinyLlama-bf16), use `load_native` which preserves the on-disk dtype.
///
/// # Returns
/// `(tensors, config_metadata)` — the tensor map and any metadata
/// key-value strings found in the `__metadata__` header entry.
pub fn load(path: &Path) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_impl(path, /* upcast_bf16 */ true)
}

/// Load a SafeTensors file preserving on-disk dtype (no BF16 → F32 upcast).
///
/// Use this when the target device is CUDA and you want native bf16
/// tensors (roughly halves memory + weight-streaming bandwidth vs the
/// upcasting `load()`). The returned tensors sit on CPU as bf16; call
/// your backend's `to_device` to move them.
pub fn load_native(
    path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_impl(path, /* upcast_bf16 */ false)
}

/// Load either one SafeTensors file, a Hugging Face SafeTensors index, or a
/// checkpoint directory containing `model.safetensors.index.json`.
pub fn load_native_path(
    path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_path(path, load_native)
}

type Checkpoint<T> = (HashMap<String, T>, HashMap<String, String>);

fn load_path<T>(
    path: &Path,
    mut load_shard: impl FnMut(&Path) -> Result<Checkpoint<T>, String>,
) -> Result<Checkpoint<T>, String> {
    let resolved = resolve_checkpoint(path)?;
    if is_index(&resolved) {
        load_shards(&resolved, load_shard)
    } else {
        load_shard(&resolved)
    }
}

/// List the SafeTensors files of a checkpoint without reading tensor data.
/// Accepts the same inputs as [`load_native_path`]; an index yields its shards
/// in name order, after the same shard-path checks.
pub fn safetensors_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    let resolved = resolve_checkpoint(path)?;
    if !is_index(&resolved) {
        return Ok(vec![resolved]);
    }
    let (_, shards) = read_index(&resolved)?;
    let parent = resolved.parent().unwrap_or_else(|| Path::new("."));
    Ok(shards.iter().map(|shard| parent.join(shard)).collect())
}

fn is_index(path: &Path) -> bool {
    path.extension().and_then(|value| value.to_str()) == Some("json")
}

/// Resolve a directory to its index or single SafeTensors file.
fn resolve_checkpoint(path: &Path) -> Result<PathBuf, String> {
    if path.is_dir() {
        let index = path.join("model.safetensors.index.json");
        if index.is_file() {
            return Ok(index);
        }
        let model = path.join("model.safetensors");
        if model.is_file() {
            return Ok(model);
        }
        let mut candidates = std::fs::read_dir(path)
            .map_err(|e| {
                format!(
                    "failed to read checkpoint directory {}: {e}",
                    path.display()
                )
            })?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|candidate| {
                candidate.extension().and_then(|value| value.to_str()) == Some("safetensors")
            })
            .collect::<Vec<_>>();
        candidates.sort();
        return match candidates.as_slice() {
            [only] => Ok(only.clone()),
            [] => Err(format!(
                "no SafeTensors model or index in {}",
                path.display()
            )),
            _ => Err(format!(
                "multiple SafeTensors files but no model.safetensors.index.json in {}",
                path.display()
            )),
        };
    }
    Ok(path.to_path_buf())
}

/// Parse an index and return its shard names after rejecting unsafe paths.
fn read_index(index_path: &Path) -> Result<(SafetensorsIndex, BTreeSet<String>), String> {
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
    let index: SafetensorsIndex = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid SafeTensors index {}: {e}", index_path.display()))?;
    if index.weight_map.is_empty() {
        return Err(format!(
            "SafeTensors index {} has an empty weight_map",
            index_path.display()
        ));
    }
    let shards = index.weight_map.values().cloned().collect::<BTreeSet<_>>();
    for shard in &shards {
        let shard_path = Path::new(shard);
        if shard_path.is_absolute()
            || shard_path
                .components()
                .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(format!(
                "unsafe shard path `{shard}` in {}",
                index_path.display()
            ));
        }
    }
    Ok((index, shards))
}

/// Load all shards named by a Hugging Face `*.safetensors.index.json` file.
/// Each indexed tensor is checked against the shard in which it was found.
pub fn load_native_sharded(
    index_path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_shards(index_path, load_native)
}

fn load_shards<T>(
    index_path: &Path,
    mut load_shard: impl FnMut(&Path) -> Result<Checkpoint<T>, String>,
) -> Result<Checkpoint<T>, String> {
    let (index, shards) = read_index(index_path)?;
    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let mut tensors = HashMap::with_capacity(index.weight_map.len());
    let mut metadata = HashMap::new();

    for shard in shards {
        let (shard_tensors, shard_metadata) = load_shard(&parent.join(&shard))?;
        metadata.extend(shard_metadata);
        for (name, tensor) in shard_tensors {
            let Some(expected_shard) = index.weight_map.get(&name) else {
                continue;
            };
            if expected_shard != &shard {
                return Err(format!(
                    "tensor `{name}` was found in `{shard}`, index assigns it to `{expected_shard}`"
                ));
            }
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(format!("duplicate indexed tensor `{name}`"));
            }
        }
    }
    let missing = index
        .weight_map
        .keys()
        .filter(|name| !tensors.contains_key(*name))
        .take(8)
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "SafeTensors shards are missing indexed tensors: {}",
            missing.join(", ")
        ));
    }
    Ok((tensors, metadata))
}

/// Parsed descriptor for one tensor inside a SafeTensors shard.
///
/// `file_offset` is the absolute byte offset from the start of the file (header
/// prefix already added), ready to pass directly into [`StorageBackend::read`],
/// [`StorageBackend::prefetch`], or [`StorageBackend::map_buffer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpan {
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Indexed SafeTensors header backed by any [`StorageBackend`].
///
/// Only the JSON header is read on open; tensor payloads can be loaded on
/// demand (`load_tensor`) or prefetched asynchronously (`prefetch_tensor`)
/// through the underlying [`StorageBackend`] without touching `memmap2`.
pub struct SafeTensorsStore<'a> {
    backend: &'a dyn StorageBackend,
    tensors: HashMap<String, TensorSpan>,
    metadata: HashMap<String, String>,
}

impl<'a> SafeTensorsStore<'a> {
    /// Parse the SafeTensors header via `backend` without reading tensor bodies.
    pub fn open(backend: &'a dyn StorageBackend) -> Result<Self, String> {
        let file_len = backend.file_len();
        if file_len < 8 {
            return Err("file too small to be a SafeTensors file".into());
        }

        let mut header_len_bytes = [0u8; 8];
        backend
            .read(0, &mut header_len_bytes)
            .map_err(|e| format!("failed to read SafeTensors header length: {e}"))?;
        let header_len = u64::from_le_bytes(header_len_bytes);
        let data_start = 8u64
            .checked_add(header_len)
            .ok_or_else(|| "SafeTensors header length overflow".to_string())?;
        if file_len < data_start {
            return Err(format!(
                "file too small: expected at least {data_start} bytes, got {file_len}"
            ));
        }

        let header_len_usize = usize::try_from(header_len)
            .map_err(|_| format!("SafeTensors header length {header_len} exceeds usize"))?;
        let mut header_buf = vec![0u8; header_len_usize];
        backend
            .read(8, &mut header_buf)
            .map_err(|e| format!("failed to read SafeTensors header: {e}"))?;

        let header_json = std::str::from_utf8(&header_buf)
            .map_err(|e| format!("invalid UTF-8 in header: {e}"))?;
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_str(header_json).map_err(|e| format!("JSON parse error: {e}"))?;

        let mut metadata = HashMap::new();
        if let Some(serde_json::Value::Object(meta)) = raw.get("__metadata__") {
            for (k, v) in meta {
                if let Some(s) = v.as_str() {
                    metadata.insert(k.clone(), s.to_string());
                }
            }
        }

        let mut tensors = HashMap::with_capacity(raw.len());
        for (name, value) in &raw {
            if name == "__metadata__" {
                continue;
            }
            let info: TensorInfo = serde_json::from_value(value.clone())
                .map_err(|e| format!("failed to parse tensor '{name}': {e}"))?;
            let dtype = parse_dtype(&info.dtype)
                .ok_or_else(|| format!("unsupported dtype '{}' for tensor '{name}'", info.dtype))?;
            let [start, end] = info.data_offsets;
            if end < start {
                return Err(format!(
                    "tensor '{name}': inverted data_offsets [{start}, {end}]"
                ));
            }
            let abs_start = data_start
                .checked_add(start as u64)
                .ok_or_else(|| format!("tensor '{name}': offset overflow"))?;
            let abs_end = data_start
                .checked_add(end as u64)
                .ok_or_else(|| format!("tensor '{name}': end offset overflow"))?;
            if abs_end > file_len {
                return Err(format!(
                    "tensor '{name}': data_offsets [{start}, {end}] exceed file size {file_len}"
                ));
            }
            tensors.insert(
                name.clone(),
                TensorSpan {
                    name: name.clone(),
                    dtype,
                    shape: Shape::from(info.shape),
                    file_offset: abs_start,
                    byte_len: end - start,
                },
            );
        }

        Ok(Self {
            backend,
            tensors,
            metadata,
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn span(&self, name: &str) -> Option<&TensorSpan> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Issue an asynchronous prefetch for `name` through the underlying
    /// [`StorageBackend`], returning its leased [`apxinf_core::MappedBuffer`].
    pub fn prefetch_tensor(&self, name: &str) -> Result<apxinf_core::MappedBuffer, StorageError> {
        let span = self.tensors.get(name).ok_or_else(|| {
            StorageError::InvalidAlignment(format!("unknown tensor '{name}'"))
        })?;
        self.backend.prefetch(span.file_offset, span.byte_len)
    }

    /// Read a single tensor on demand via [`StorageBackend::read`].
    pub fn load_tensor(&self, name: &str, upcast_bf16: bool) -> Result<Tensor, String> {
        let span = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("unknown tensor '{name}'"))?;
        let mut bytes = vec![0u8; span.byte_len];
        if span.byte_len > 0 {
            let n = self
                .backend
                .read(span.file_offset, &mut bytes)
                .map_err(|e| format!("failed to read tensor '{name}': {e}"))?;
            if n != span.byte_len {
                return Err(format!(
                    "short read for tensor '{name}': expected {} bytes, got {n}",
                    span.byte_len
                ));
            }
        }
        build_tensor(name, span.shape.clone(), span.dtype, bytes, upcast_bf16)
    }

    /// Materialize every tensor in this shard via [`StorageBackend::read`].
    pub fn load_all(
        &self,
        upcast_bf16: bool,
    ) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
        let mut out = HashMap::with_capacity(self.tensors.len());
        for name in self.tensors.keys() {
            let tensor = self.load_tensor(name, upcast_bf16)?;
            out.insert(name.clone(), tensor);
        }
        Ok((out, self.metadata.clone()))
    }
}

fn build_tensor(
    name: &str,
    shape: Shape,
    dtype: DType,
    bytes: Vec<u8>,
    upcast_bf16: bool,
) -> Result<Tensor, String> {
    if dtype == DType::BF16 && upcast_bf16 {
        let bf16_data: &[half::bf16] = bytemuck::cast_slice(&bytes);
        let f32_data: Vec<f32> = bf16_data.iter().map(|b| b.to_f32()).collect();
        Tensor::from_f32(shape.dims().to_vec(), &f32_data)
            .map_err(|e| format!("tensor '{name}' bf16->f32 conversion error: {e}"))
    } else {
        Tensor::from_raw(shape, dtype, Device::Cpu, bytes)
            .map_err(|e| format!("tensor '{name}' construction error: {e}"))
    }
}

/// Load a single SafeTensors shard through any [`StorageBackend`], preserving
/// on-disk dtypes (the trait-decoupled equivalent of [`load_native`]).
pub fn load_native_from_storage(
    backend: &dyn StorageBackend,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    SafeTensorsStore::open(backend)?.load_all(/* upcast_bf16 */ false)
}

/// Load a single SafeTensors file, sharded index, or checkpoint directory by
/// opening each shard through `open_shard` (e.g. `apxinf_storage::opener_for`).
pub fn load_native_path_with_storage<F, B>(
    path: &Path,
    mut open_shard: F,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String>
where
    F: FnMut(&Path) -> Result<B, StorageError>,
    B: std::ops::Deref<Target = dyn StorageBackend>,
{
    load_path(path, |shard| {
        let backend = open_shard(shard)
            .map_err(|e| format!("failed to open storage for {}: {e}", shard.display()))?;
        load_native_from_storage(&*backend)
    })
}

/// One validated tensor view. The last view of a shard releases its mapping.
pub struct MappedTensor {
    file: Arc<FileStorageBackend>,
    span: TensorSpan,
}

impl MappedTensor {
    pub fn shape(&self) -> &Shape {
        &self.span.shape
    }

    pub fn dtype(&self) -> DType {
        self.span.dtype
    }

    pub fn bytes(&self) -> Result<&[u8], StorageError> {
        self.file.bytes(self.span.file_offset, self.span.byte_len)
    }
}

/// Open the same checkpoints as [`load_native_path`] without copying payloads.
/// Keep the files unchanged until all views have been dropped.
pub fn load_mapped_path(path: &Path) -> Result<Checkpoint<MappedTensor>, String> {
    load_path(path, |shard| {
        let file = Arc::new(FileStorageBackend::open(shard).map_err(|e| e.to_string())?);
        let store = SafeTensorsStore::open(file.as_ref())?;
        let mut tensors = HashMap::with_capacity(store.tensors.len());
        for (name, span) in store.tensors {
            let expected = span
                .shape
                .dims()
                .iter()
                .try_fold(span.dtype.size_in_bytes(), |n, &dim| n.checked_mul(dim))
                .ok_or_else(|| format!("tensor '{name}': byte length overflow"))?;
            if expected != span.byte_len {
                return Err(format!(
                    "tensor '{name}': expected {expected} bytes, got {}",
                    span.byte_len
                ));
            }
            tensors.insert(
                name,
                MappedTensor {
                    file: Arc::clone(&file),
                    span,
                },
            );
        }
        Ok((tensors, store.metadata))
    })
}

fn load_impl(
    path: &Path,
    upcast_bf16: bool,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    let backend = FileStorageBackend::open(path).map_err(|e| e.to_string())?;
    SafeTensorsStore::open(&backend)?.load_all(upcast_bf16)
}

/// Try to extract a ModelConfig from SafeTensors metadata.
/// Falls back to TinyLlama defaults for any missing fields.
pub fn config_from_metadata(metadata: &HashMap<String, String>) -> ModelConfig {
    // HuggingFace stores config as JSON in the __metadata__ section
    // Key: "config" (or individual keys like "hidden_size", etc.)
    // Try to parse a JSON config blob first
    if let Some(config_json) = metadata.get("config") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(config_json) {
            return ModelConfig {
                hidden_size: v["hidden_size"].as_u64().unwrap_or(2048) as usize,
                intermediate_size: v["intermediate_size"].as_u64().unwrap_or(5632) as usize,
                n_layers: v["num_hidden_layers"].as_u64().unwrap_or(22) as usize,
                n_heads: v["num_attention_heads"].as_u64().unwrap_or(32) as usize,
                n_kv_heads: v["num_key_value_heads"].as_u64().unwrap_or(4) as usize,
                vocab_size: v["vocab_size"].as_u64().unwrap_or(32000) as usize,
                max_seq_len: v["max_position_embeddings"].as_u64().unwrap_or(2048) as usize,
                rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
                rms_norm_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            };
        }
    }
    // Fall back to per-key metadata (some exporters write individual keys)
    ModelConfig {
        hidden_size: parse_meta_usize(metadata, "hidden_size", 2048),
        intermediate_size: parse_meta_usize(metadata, "intermediate_size", 5632),
        n_layers: parse_meta_usize(metadata, "num_hidden_layers", 22),
        n_heads: parse_meta_usize(metadata, "num_attention_heads", 32),
        n_kv_heads: parse_meta_usize(metadata, "num_key_value_heads", 4),
        vocab_size: parse_meta_usize(metadata, "vocab_size", 32000),
        max_seq_len: parse_meta_usize(metadata, "max_position_embeddings", 2048),
        rope_theta: parse_meta_f32(metadata, "rope_theta", 10000.0),
        rms_norm_eps: parse_meta_f32(metadata, "rms_norm_eps", 1e-5),
    }
}

fn parse_meta_usize(m: &HashMap<String, String>, key: &str, default: usize) -> usize {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_meta_f32(m: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_dtype(s: &str) -> Option<DType> {
    match s {
        "F32" => Some(DType::F32),
        "F16" => Some(DType::F16),
        "BF16" => Some(DType::BF16),
        "F8_E4M3" => Some(DType::F8E4M3),
        // SafeTensors has no sub-byte float dtype, so quantizers that emit
        // packed FP4 store it as U8 with the trailing dimension halved.
        // `E2M1Pair` means exactly that -- one byte holding two E2M1 values --
        // so the mapping preserves both the byte layout and the element count.
        //
        // This assumes U8 tensors in a checkpoint are packed FP4. If a
        // checkpoint ever stores genuine byte data under U8, the mismatch
        // surfaces at the model layer as a dtype error rather than silently
        // producing wrong numbers, because every consumer of `E2M1Pair`
        // requires the NVFP4 quantization contract.
        "U8" => Some(DType::E2M1Pair),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Build a minimal SafeTensors file in memory.
    fn make_safetensors(tensors: &[(&str, DType, &[usize], &[u8])]) -> Vec<u8> {
        // Build JSON header
        let mut data_offset = 0usize;
        let mut tensor_entries = Vec::new();

        for (name, dtype, shape, data) in tensors {
            let dtype_str = match dtype {
                DType::F32 => "F32",
                DType::F16 => "F16",
                DType::BF16 => "BF16",
                DType::F8E4M3 => "F8_E4M3",
                DType::E2M1Pair => "U8",
                #[allow(unreachable_patterns)]
                other => panic!("fixture does not support dtype {other}"),
            };
            let shape_json: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let end = data_offset + data.len();
            tensor_entries.push(format!(
                r#""{name}": {{"dtype": "{dtype_str}", "shape": [{shape}], "data_offsets": [{start}, {end}]}}"#,
                shape = shape_json.join(", "),
                start = data_offset,
            ));
            data_offset = end;
        }

        let header_json = format!("{{{}}}", tensor_entries.join(", "));
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut out = Vec::new();
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        for (_, _, _, data) in tensors {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn test_load_f32_tensor() {
        let data: Vec<u8> = vec![1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("weight", DType::F32, &[2, 2], &data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        assert!(tensors.contains_key("weight"));
        let t = &tensors["weight"];
        assert_eq!(t.shape().dims(), &[2, 2]);
        assert_eq!(t.dtype(), DType::F32);
        let got = t.as_f32().unwrap();
        assert_eq!(got, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_load_multiple_tensors() {
        let a_data: Vec<u8> = vec![1.0f32, 2.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let b_data: Vec<u8> = vec![10.0f32, 20.0, 30.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[
            ("a", DType::F32, &[2], &a_data),
            ("b", DType::F32, &[3], &b_data),
        ]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["a"].numel(), 2);
        assert_eq!(tensors["b"].numel(), 3);
    }

    #[test]
    fn test_load_bf16_tensor() {
        use half::bf16;
        let bf16_data: Vec<u8> = vec![bf16::from_f32(1.0), bf16::from_f32(2.0)]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("w", DType::BF16, &[2], &bf16_data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        // BF16 is converted to F32 during loading for compatibility
        assert_eq!(tensors["w"].dtype(), DType::F32);
        let data = tensors["w"].as_f32().unwrap();
        assert!((data[0] - 1.0).abs() < 1e-3);
        assert!((data[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_load_native_bf16_preserves_dtype() {
        use half::bf16;
        let bf16_data: Vec<u8> = vec![bf16::from_f32(1.5), bf16::from_f32(-2.25)]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("w", DType::BF16, &[2], &bf16_data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        // load_native keeps bf16 as bf16 — the on-disk dtype is preserved.
        let (tensors, _) = load_native(tmp.path()).unwrap();
        assert_eq!(tensors["w"].dtype(), DType::BF16);
        let data = tensors["w"].as_bf16().unwrap();
        assert!((data[0].to_f32() - 1.5).abs() < 1e-3);
        assert!((data[1].to_f32() - -2.25).abs() < 1e-3);
    }

    #[test]
    fn mapped_bf16_view_outlives_the_tensor_map() {
        let bytes = [0x80, 0x3f, 0x00, 0xc0];
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&make_safetensors(&[
            ("a", DType::F32, &[], &[0; 4]),
            ("b", DType::BF16, &[1, 2], &bytes),
        ]))
        .unwrap();
        let (mut mapped, _) = load_mapped_path(tmp.path()).unwrap();
        let tensor = mapped.remove("b").unwrap();
        drop(mapped);
        assert_eq!(tensor.dtype(), DType::BF16);
        assert_eq!(tensor.shape().dims(), &[1, 2]);
        assert_eq!(tensor.bytes().unwrap(), &bytes);
    }

    #[test]
    fn mapped_rejects_invalid_tensor_spans_before_upload() {
        for (dim, expected) in [
            (2, "expected 4 bytes"),
            (usize::MAX, "byte length overflow"),
        ] {
            let mut tmp = NamedTempFile::new().unwrap();
            tmp.write_all(&make_safetensors(&[("w", DType::BF16, &[dim], &[0, 0])]))
                .unwrap();
            let error = load_mapped_path(tmp.path()).err().unwrap();
            assert!(error.contains(expected), "{error}");
        }
        let mut truncated = make_safetensors(&[("w", DType::BF16, &[1], &[0, 0])]);
        truncated.pop();
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&truncated).unwrap();
        let error = load_mapped_path(tmp.path()).err().unwrap();
        assert!(error.contains("exceed file size"), "{error}");
    }

    #[test]
    fn test_unsupported_dtype_skipped() {
        // Build a header with an INT8 tensor — should fail gracefully
        let header_json = r#"{"x": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]}}"#;
        let header_len = header_json.len() as u64;
        let mut file_bytes = header_len.to_le_bytes().to_vec();
        file_bytes.extend_from_slice(header_json.as_bytes());
        file_bytes.extend_from_slice(&[0u8; 4]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let result = load(tmp.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("unsupported dtype"));
    }

    #[test]
    fn test_u8_loads_as_packed_fp4_preserving_bytes() {
        // A quantizer writes packed FP4 as U8 with the trailing dimension
        // halved: this [2, 3] U8 tensor encodes a [2, 6] FP4 operand.
        let packed: [u8; 6] = [0x21, 0x43, 0x65, 0x07, 0x12, 0x34];
        let file_bytes = make_safetensors(&[("w", DType::E2M1Pair, &[2, 3], &packed)]);
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load_native(tmp.path()).unwrap();
        let tensor = &tensors["w"];
        assert_eq!(tensor.dtype(), DType::E2M1Pair);
        // The shape stays physical; the caller derives logical K as 2 * 3.
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.as_e2m1_pairs().unwrap(), &packed);
    }

    #[test]
    fn test_load_native_sharded_index() {
        let directory = tempfile::tempdir().unwrap();
        let a_data = [half::f16::from_f32(1.5)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let b_data = [half::f16::from_f32(-2.0)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(
            directory.path().join("model-00001-of-00002.safetensors"),
            make_safetensors(&[("a", DType::F16, &[1], &a_data)]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model-00002-of-00002.safetensors"),
            make_safetensors(&[("b", DType::F16, &[1], &b_data)]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let (tensors, _) = load_native_path(directory.path()).unwrap();
        let (mapped, _) = load_mapped_path(directory.path()).unwrap();
        assert_eq!(mapped.len(), tensors.len());
        for (name, tensor) in &tensors {
            assert_eq!(mapped[name].dtype(), tensor.dtype());
            assert_eq!(mapped[name].shape(), tensor.shape());
            assert_eq!(
                mapped[name].bytes().unwrap(),
                tensor.storage().as_cpu().unwrap()
            );
        }
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["a"].dtype(), DType::F16);
        assert_eq!(tensors["b"].as_f16().unwrap()[0].to_f32(), -2.0);
        assert_eq!(
            safetensors_files(directory.path()).unwrap(),
            [
                directory.path().join("model-00001-of-00002.safetensors"),
                directory.path().join("model-00002-of-00002.safetensors"),
            ]
        );
    }

    #[test]
    fn mapped_rejects_misassigned_shard() {
        let directory = tempfile::tempdir().unwrap();
        let index = directory.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"x":"b.safetensors","y":"a.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("a.safetensors"),
            make_safetensors(&[("x", DType::BF16, &[1], &[0, 0])]),
        )
        .unwrap();
        let error = load_mapped_path(&index).err().unwrap();
        assert!(
            error.contains("index assigns it to `b.safetensors`"),
            "{error}"
        );
    }

    #[test]
    fn test_safetensors_files_resolves_without_reading_tensors() {
        let directory = tempfile::tempdir().unwrap();
        let only = directory.path().join("weights.safetensors");
        std::fs::write(&only, b"not parsed").unwrap();
        assert_eq!(safetensors_files(directory.path()).unwrap(), [only.clone()]);
        assert_eq!(safetensors_files(&only).unwrap(), [only]);

        std::fs::write(directory.path().join("second.safetensors"), b"").unwrap();
        assert!(safetensors_files(directory.path())
            .unwrap_err()
            .contains("no model.safetensors.index.json"));

        for shard in ["../outside.safetensors", "/abs.safetensors"] {
            let index = directory.path().join("model.safetensors.index.json");
            std::fs::write(&index, format!(r#"{{"weight_map":{{"a":"{shard}"}}}}"#)).unwrap();
            assert!(safetensors_files(directory.path())
                .unwrap_err()
                .contains("unsafe shard path"));
            assert!(load_native_path(directory.path())
                .unwrap_err()
                .contains("unsafe shard path"));
        }
    }

    #[test]
    fn test_safetensors_store_on_demand_and_prefetch_via_storage_backend() {
        let a_data: Vec<u8> = vec![1.5f32, -2.5]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let b_data: Vec<u8> = vec![10.0f32, 20.0, 30.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[
            ("layer0.weight", DType::F32, &[2], &a_data),
            ("layer1.weight", DType::F32, &[3], &b_data),
        ]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();
        tmp.flush().unwrap();

        let backend = FileStorageBackend::open(tmp.path()).unwrap();
        let store = SafeTensorsStore::open(&backend).unwrap();
        let span = store.span("layer1.weight").unwrap();
        assert_eq!(span.byte_len, 12);

        let mapped = store.prefetch_tensor("layer1.weight").unwrap();
        assert_eq!(mapped.len, 12);
        backend.wait_lease(mapped.slot, mapped.generation).unwrap();

        let t1 = store.load_tensor("layer1.weight", false).unwrap();
        assert_eq!(t1.as_f32().unwrap(), &[10.0, 20.0, 30.0]);
    }

    #[test]
    fn test_load_native_path_with_storage_opener() {
        let directory = tempfile::tempdir().unwrap();
        let data: Vec<u8> = vec![4.0f32, 8.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        std::fs::write(
            directory.path().join("model.safetensors"),
            make_safetensors(&[("w", DType::F32, &[2], &data)]),
        )
        .unwrap();

        let opener = apxinf_storage::opener_for(apxinf_storage::StorageKind::File);
        let (tensors, _) = load_native_path_with_storage(directory.path(), |p| opener(p)).unwrap();
        assert_eq!(tensors["w"].as_f32().unwrap(), &[4.0, 8.0]);
    }

    #[cfg(all(feature = "metal-native", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_load_native_from_metal_storage_backend() {
        let data: Vec<u8> = (0..1024usize)
            .map(|i| i as f32)
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("weight", DType::F32, &[32, 32], &data)]);
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();
        tmp.flush().unwrap();

        let metal = apxinf_storage::MetalStorageBackend::open(
            tmp.path(),
            apxinf_storage::Geometry {
                slot_bytes: 64 * 1024,
                slot_count: 2,
                max_loads_per_batch: 8,
            },
        )
        .unwrap();

        let (tensors, _) = load_native_from_storage(&metal).unwrap();
        let got = tensors["weight"].as_f32().unwrap();
        assert_eq!(got.len(), 1024);
        assert_eq!(got[0], 0.0);
        assert_eq!(got[1023], 1023.0);
    }
}
