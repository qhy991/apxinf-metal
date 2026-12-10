//! The engine, its ring geometry, and the slot view over the native half.

use core::ffi::c_char;
use std::ffi::CString;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use crate::error::{IoError, RoundStatus};
use crate::ffi::{self, ApxIoExtent, ApxIoLease, Handle};
use crate::lease::{Lease, LeaseId};
use crate::request::{validate_extents, DeviceSourceConfig, Extent};
use crate::source::DeviceSource;
use crate::MetalBuffer;

/// Ring geometry, fixed at open. `slot_count * slot_bytes` plus one outstanding
/// IO command buffer per slot is the whole memory bound the ring imposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub slot_bytes: u64,
    /// 2 for weights, 4..8 for deep KV prefetch.
    pub slot_count: u32,
    /// `loadBuffer` calls per IO command buffer.
    pub max_loads_per_batch: u32,
}

/// The shared native engine and its fixed metadata. Held by `Engine`, every
/// `Lease`, and every `DeviceSource`, so the native handle outlives the last
/// user of it. All mutable state lives on the native side behind its own lock.
pub(crate) struct EngineCore {
    handle: Handle,
    geometry: Geometry,
    file_len: u64,
}

impl EngineCore {
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }
    pub(crate) fn geometry(&self) -> Geometry {
        self.geometry
    }
    pub(crate) fn file_len(&self) -> u64 {
        self.file_len
    }
    pub(crate) fn lease_of(&self, slot: u32, generation: u64) -> ApxIoLease {
        ApxIoLease { slot, generation }
    }
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::apx_io_engine_free(self.handle) }
        }
    }
}

// The native handle is an opaque ObjC++ object whose public entry points are
// internally locked; sharing it across the submitter thread and the consumer
// is the engine's design.
unsafe impl Send for EngineCore {}
unsafe impl Sync for EngineCore {}

/// One engine = one file = one `MTLIOCommandQueue`, one `MTLIOFileHandle`, and
/// the slot ring and its events. Opening the same path twice yields two
/// independent engines.
pub struct Engine {
    core: Arc<EngineCore>,
}

impl Engine {
    pub fn open(path: &Path, geometry: Geometry) -> Result<Engine, IoError> {
        if geometry.slot_bytes == 0
            || geometry.slot_count == 0
            || geometry.max_loads_per_batch == 0
        {
            return Err(IoError::Config(
                "slot_bytes, slot_count and max_loads_per_batch must be non-zero".into(),
            ));
        }
        let bytes = path.to_string_lossy();
        let c_path = CString::new(bytes.as_bytes())
            .map_err(|_| IoError::Config("path contains a NUL byte".into()))?;
        let mut handle: Handle = ptr::null_mut();
        let mut file_len: u64 = 0;
        let rc = unsafe {
            ffi::apx_io_engine_open(
                c_path.as_ptr(),
                geometry.slot_bytes,
                geometry.slot_count,
                geometry.max_loads_per_batch,
                &mut file_len,
                &mut handle,
            )
        };
        if rc != ffi::OK {
            return Err(ffi::error_from(rc));
        }
        if handle.is_null() {
            return Err(IoError::Unavailable);
        }
        Ok(Engine {
            core: Arc::new(EngineCore { handle, geometry, file_len }),
        })
    }

    pub fn geometry(&self) -> Geometry {
        self.core.geometry()
    }

    pub fn file_len(&self) -> u64 {
        self.core.file_len()
    }

    #[allow(dead_code)] // read by the native harness only
    pub(crate) fn handle(&self) -> Handle {
        self.core.handle()
    }

    /// Lease the next ring slot and encode this batch into it now. Validates
    /// every extent against `file_len` and `slot_bytes`, rejects overlapping
    /// destination ranges and a batch larger than `max_loads_per_batch`, and
    /// returns `IoError::InvalidExtent` before any IO exists.
    pub fn submit(&mut self, extents: &[Extent]) -> Result<Lease, IoError> {
        let geometry = self.core.geometry();
        if let Err(why) =
            validate_extents(extents, self.core.file_len(), geometry.slot_bytes, geometry.max_loads_per_batch)
        {
            return Err(IoError::InvalidExtent(why));
        }
        let raw: Vec<ApxIoExtent> = extents
            .iter()
            .map(|e| ApxIoExtent {
                file_offset: e.file_offset,
                dst_offset: e.dst_offset,
                len: e.len,
            })
            .collect();
        let mut out = ApxIoLease::default();
        let rc = unsafe { ffi::apx_io_submit(self.core.handle(), raw.as_ptr(), raw.len(), &mut out) };
        if rc != ffi::OK {
            return Err(ffi::error_from(rc));
        }
        Ok(Lease::new(self.core.clone(), out.slot, out.generation))
    }

    /// The slot buffer a lease landed in, for binding in the consumer's encoder.
    pub fn slot_view(&self, lease: &Lease) -> SlotView {
        let buffer = unsafe { ffi::apx_io_slot_buffer(self.core.handle(), lease.slot()) };
        SlotView {
            buffer: MetalBuffer(buffer),
            slot_bytes: self.core.geometry().slot_bytes,
        }
    }

    /// Terminal state of one lease's IO. `Pending` means still in flight. Takes
    /// a [`LeaseId`] so a consumer can consult it after the lease's consuming
    /// fate, which is the only point at which the bytes are authoritative.
    pub fn round_status(&self, lease: &LeaseId) -> Result<RoundStatus, IoError> {
        let rc = unsafe {
            ffi::apx_io_round_status(self.core.handle(), self.core.lease_of(lease.slot, lease.generation))
        };
        RoundStatus::from_code(rc).ok_or_else(|| ffi::error_from(rc))
    }

    /// The error a lease's IO produced, if any. Safe to call after the round,
    /// through a [`LeaseId`] captured before the lease's consuming fate.
    pub fn lease_error(&self, lease: &LeaseId) -> Option<IoError> {
        let mut msg: *const c_char = ptr::null();
        let rc = unsafe {
            ffi::apx_io_lease_error(
                self.core.handle(),
                self.core.lease_of(lease.slot, lease.generation),
                &mut msg,
            )
        };
        match rc {
            ffi::OK => None,
            ffi::DEVICE => Some(IoError::Device(ffi::cstr(msg))),
            ffi::CANCELLED => Some(IoError::Cancelled),
            ffi::CONFIG => Some(IoError::Config(ffi::cstr(msg))),
            _ => Some(IoError::Unavailable),
        }
    }

    /// Best-effort `tryCancel` plus CPU-signalling both of the lease's events.
    /// Consumes the lease.
    pub fn cancel(&self, lease: Lease) -> Result<(), IoError> {
        lease.cancel()
    }

    /// Clears the sticky device error. Generations are never rewound.
    pub fn reset(&mut self) -> Result<(), IoError> {
        let rc = unsafe { ffi::apx_io_reset(self.core.handle()) };
        if rc != ffi::OK {
            return Err(ffi::error_from(rc));
        }
        Ok(())
    }

    /// One device-produced request channel. One per engine in v1.
    pub fn bind_device_source(&mut self, cfg: DeviceSourceConfig) -> Result<DeviceSource, IoError> {
        let mut out: Handle = ptr::null_mut();
        let rc = unsafe {
            ffi::apx_io_bind_source(
                self.core.handle(),
                cfg.index_capacity,
                cfg.page_table.base_offset,
                cfg.page_table.page_bytes,
                &mut out,
            )
        };
        if rc != ffi::OK {
            return Err(ffi::error_from(rc));
        }
        Ok(DeviceSource::new(self.core.clone()))
    }
}

/// The slot a lease holds. `range` validates the span against `slot_bytes`, so
/// an out-of-slot destination span cannot be constructed from this view.
#[derive(Copy, Clone)]
pub struct SlotView {
    pub(crate) buffer: MetalBuffer,
    pub(crate) slot_bytes: u64,
}

impl SlotView {
    pub fn buffer(&self) -> MetalBuffer {
        self.buffer
    }
    /// CPU-accessible pointer to the shared Metal slot buffer's contents, or
    /// null when built without the `native` feature.
    pub fn contents_ptr(&self) -> *const u8 {
        unsafe { ffi::apx_io_buffer_contents(self.buffer.raw()) }
    }
    pub fn bytes(&self) -> u64 {
        self.slot_bytes
    }
    pub fn range(&self, offset: u64, len: u64) -> Result<(u64, u64), IoError> {
        if offset > self.slot_bytes || len > self.slot_bytes - offset {
            return Err(IoError::InvalidExtent(
                "destination span exceeds the slot".into(),
            ));
        }
        Ok((offset, len))
    }
}
