//! Metal storage backend wrapping [`apxinf_io::Engine`].
//!
//! Preserves all `apxinf-io` invariants (ring-slot leasing, two-stage CPU wait
//! or GPU recycle, on-device `MTLSharedEvent` synchronization, and sparse
//! `PageTable` / `DeviceSource` access) while presenting the backend-agnostic
//! [`StorageBackend`] interface defined in `apxinf-core`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use apxinf_core::{MappedBuffer, StorageBackend, StorageError, StorageExtent};
use apxinf_io::{
    DeviceSource, DeviceSourceConfig, Engine, Extent, Geometry, GpuCmdBuf, IoError, Lease, LeaseId,
    RoundStatus, SlotView, SyncPoint,
};

fn map_io_error(err: IoError) -> StorageError {
    match err {
        IoError::Unavailable => StorageError::Unavailable,
        IoError::Open(msg) | IoError::Device(msg) => StorageError::IoError(msg),
        IoError::InvalidExtent(msg) => StorageError::InvalidAlignment(msg),
        IoError::Cancelled => StorageError::Cancelled,
        IoError::Config(msg) => StorageError::BackendNotReady(msg),
    }
}

struct EngineState {
    io_engine: Engine,
    in_flight: HashMap<(u32, u64), Lease>,
}

/// [`StorageBackend`] adapter over [`apxinf_io::Engine`].
///
/// The underlying `apxinf_io::Engine` requires `&mut self` for `submit` and
/// `bind_device_source`, whereas [`StorageBackend`] uses `&self` for shared
/// concurrent access; interior synchronization is provided by a `Mutex` over
/// the engine and its tracked in-flight [`Lease`] table.
pub struct MetalStorageBackend {
    state: Mutex<EngineState>,
    file_len: u64,
    geometry: Geometry,
}

impl MetalStorageBackend {
    /// Open a backing file with an explicit `apxinf_io::Geometry`.
    pub fn open(path: &Path, geometry: Geometry) -> Result<Self, StorageError> {
        let io_engine = Engine::open(path, geometry).map_err(map_io_error)?;
        Ok(Self::from_engine(io_engine))
    }

    /// Wrap an already-opened [`apxinf_io::Engine`] without modifying its state.
    pub fn from_engine(io_engine: Engine) -> Self {
        let file_len = io_engine.file_len();
        let geometry = io_engine.geometry();
        Self {
            state: Mutex::new(EngineState {
                io_engine,
                in_flight: HashMap::new(),
            }),
            file_len,
            geometry,
        }
    }

    /// Ring geometry of the wrapped `apxinf-io` engine.
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    /// Submit a raw `apxinf-io` extent batch and return both the [`Lease`] and
    /// its [`SlotView`] for callers that need direct GPU-stage `awaits()` /
    /// `recycle_on(cmdbuf)` pipelining.
    pub fn submit_extents(&self, extents: &[Extent]) -> Result<(Lease, SlotView), StorageError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        let lease = guard.io_engine.submit(extents).map_err(map_io_error)?;
        let view = guard.io_engine.slot_view(&lease);
        Ok((lease, view))
    }

    /// Bind a GPU-driven sparse [`DeviceSource`] (e.g. KV-cache [`apxinf_io::PageTable`]
    /// selection) on the wrapped engine.
    pub fn bind_device_source(
        &self,
        cfg: DeviceSourceConfig,
    ) -> Result<DeviceSource, StorageError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        guard
            .io_engine
            .bind_device_source(cfg)
            .map_err(map_io_error)
    }

    /// Obtain the on-device [`SyncPoint`] for an in-flight tracked lease so a
    /// Metal command buffer can encode `encode_wait` before consuming the buffer.
    pub fn sync_point(&self, slot: u32, generation: u64) -> Result<SyncPoint, StorageError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        let lease = guard.in_flight.get(&(slot, generation)).ok_or_else(|| {
            StorageError::BackendNotReady(format!(
                "no active lease for slot={slot} generation={generation}"
            ))
        })?;
        Ok(lease.awaits())
    }

    /// Stage-2 GPU consume: encode slot release onto `gpu_cmd_buf` and retire
    /// the tracked [`Lease`] from the backend without blocking the CPU.
    pub fn recycle_on_gpu(
        &self,
        slot: u32,
        generation: u64,
        gpu_cmd_buf: GpuCmdBuf,
    ) -> Result<(), StorageError> {
        let lease = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
            guard.in_flight.remove(&(slot, generation))
        };
        let lease = lease.ok_or_else(|| {
            StorageError::BackendNotReady(format!(
                "no active lease for slot={slot} generation={generation}"
            ))
        })?;
        lease.recycle_on(gpu_cmd_buf).map_err(map_io_error)
    }

    /// Query the terminal [`RoundStatus`] of a previously submitted lease.
    pub fn round_status(&self, slot: u32, generation: u64) -> Result<RoundStatus, StorageError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        guard
            .io_engine
            .round_status(&LeaseId { slot, generation })
            .map_err(map_io_error)
    }

    /// Clear a sticky device error on the underlying `apxinf-io` engine.
    pub fn reset(&self) -> Result<(), StorageError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        guard.io_engine.reset().map_err(map_io_error)
    }
}

impl StorageBackend for MetalStorageBackend {
    fn file_len(&self) -> u64 {
        self.file_len
    }

    fn prefetch(&self, offset: u64, size: usize) -> Result<MappedBuffer, StorageError> {
        let extent = StorageExtent::new(offset, 0, size as u64);
        self.prefetch_extents(&[extent])
    }

    fn prefetch_extents(&self, extents: &[StorageExtent]) -> Result<MappedBuffer, StorageError> {
        let io_extents: Vec<Extent> = extents
            .iter()
            .map(|e| Extent::new(e.file_offset, e.dst_offset, e.len))
            .collect();
        let total_len: usize = extents
            .iter()
            .map(|e| e.dst_offset.saturating_add(e.len))
            .max()
            .unwrap_or(0) as usize;

        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
        let lease = guard.io_engine.submit(&io_extents).map_err(map_io_error)?;
        let view = guard.io_engine.slot_view(&lease);
        let slot = lease.slot();
        let generation = lease.generation();
        guard.in_flight.insert((slot, generation), lease);

        Ok(MappedBuffer {
            device_address: view.buffer().as_ptr() as *const std::ffi::c_void,
            len: total_len,
            slot,
            generation,
        })
    }

    fn read(&self, offset: u64, buffer: &mut [u8]) -> Result<usize, StorageError> {
        if buffer.is_empty() {
            return Ok(0);
        }
        if offset > self.file_len || (buffer.len() as u64) > self.file_len - offset {
            return Err(StorageError::InvalidAlignment(
                "read range exceeds backing file length".into(),
            ));
        }

        let max_chunk = self.geometry.slot_bytes as usize;
        if max_chunk == 0 {
            return Err(StorageError::BackendNotReady(
                "engine slot_bytes is zero".into(),
            ));
        }

        let mut copied = 0usize;
        while copied < buffer.len() {
            let chunk_len = (buffer.len() - copied).min(max_chunk);
            let extent = Extent::new(offset + copied as u64, 0, chunk_len as u64);

            // Hold the lock across submit -> wait -> memcpy so no concurrent
            // submit can reclaim and overwrite the same ring slot before the
            // CPU copy completes.
            let mut guard = self
                .state
                .lock()
                .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
            let lease = guard.io_engine.submit(&[extent]).map_err(map_io_error)?;
            let view = guard.io_engine.slot_view(&lease);
            lease.wait().map_err(map_io_error)?;

            let src_ptr = view.contents_ptr();
            if src_ptr.is_null() {
                return Err(StorageError::Unavailable);
            }
            // Safety: `lease.wait()` has guaranteed the MTLIO load completed
            // into this shared Metal slot buffer, `chunk_len <= slot_bytes`,
            // and the mutex prevents any other submit from reusing the slot
            // while we copy out of it.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, buffer[copied..].as_mut_ptr(), chunk_len);
            }
            copied += chunk_len;
        }

        Ok(copied)
    }

    fn map_buffer(&self, offset: u64, size: usize) -> Result<MappedBuffer, StorageError> {
        // Zero-copy Metal staging: initiate the asynchronous load directly into
        // the shared MTLBuffer ring slot and expose its `id<MTLBuffer>` handle
        // via `MappedBuffer::device_address`. Callers synchronize either with
        // `sync_point` + `recycle_on_gpu` (GPU stage) or `wait_lease` (CPU stage).
        self.prefetch(offset, size)
    }

    fn wait_lease(&self, slot: u32, generation: u64) -> Result<(), StorageError> {
        let lease = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
            guard.in_flight.remove(&(slot, generation))
        };
        match lease {
            Some(lease) => lease.wait().map_err(map_io_error),
            None => Err(StorageError::BackendNotReady(format!(
                "no active lease for slot={slot} generation={generation}"
            ))),
        }
    }

    fn cancel_lease(&self, slot: u32, generation: u64) -> Result<(), StorageError> {
        let lease = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| StorageError::BackendNotReady("engine mutex poisoned".into()))?;
            guard.in_flight.remove(&(slot, generation))
        };
        match lease {
            Some(lease) => lease.cancel().map_err(map_io_error),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(all(feature = "metal-native", target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn stub_build_returns_unavailable() {
        let err = MetalStorageBackend::open(
            Path::new("/nonexistent"),
            Geometry {
                slot_bytes: 64 * 1024,
                slot_count: 2,
                max_loads_per_batch: 4,
            },
        )
        .err()
        .expect("stub build should return Unavailable");
        assert_eq!(err, StorageError::Unavailable);
    }

    #[cfg(all(feature = "metal-native", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_storage_backend_read_and_prefetch_roundtrip() {
        use std::io::Write;

        let path = std::env::temp_dir().join("apxinf-storage-metal-roundtrip.bin");
        let total = 256 * 1024usize;
        let expected: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).expect("create temp file");
            f.write_all(&expected).expect("write temp file");
            f.flush().expect("flush temp file");
        }

        let backend = MetalStorageBackend::open(
            &path,
            Geometry {
                slot_bytes: 64 * 1024,
                slot_count: 2,
                max_loads_per_batch: 8,
            },
        )
        .expect("open MetalStorageBackend");

        // Verify trait-object usability (dyn StorageBackend).
        let dyn_backend: &dyn StorageBackend = &backend;
        assert_eq!(dyn_backend.file_len(), total as u64);

        // Multi-chunk synchronous read larger than slot_bytes.
        let mut out = vec![0u8; 100 * 1024];
        let n = dyn_backend.read(16 * 1024, &mut out).expect("sync read");
        assert_eq!(n, out.len());
        assert_eq!(&out[..], &expected[16 * 1024..16 * 1024 + out.len()]);

        // Zero-copy map_buffer + wait_lease lifecycle.
        let mapped = dyn_backend.map_buffer(0, 32 * 1024).expect("map_buffer");
        assert!(!mapped.device_address.is_null());
        assert_eq!(mapped.len, 32 * 1024);
        dyn_backend
            .wait_lease(mapped.slot, mapped.generation)
            .expect("wait_lease");
        assert_eq!(
            backend
                .round_status(mapped.slot, mapped.generation)
                .expect("round_status"),
            RoundStatus::Complete
        );

        let _ = std::fs::remove_file(&path);
    }
}
