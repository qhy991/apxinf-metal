//! Two-stage asynchronous block I/O from SSD into Metal buffers.
//!
//! Invariants a reader can rely on without opening the native half:
//!  - A [`Lease`] names one ring slot and one generation. It has exactly two
//!    consuming fates, [`Lease::wait`] (CPU) and [`Lease::recycle_on`] (GPU),
//!    each taking `self`, so the same lease cannot be both waited on and
//!    recycled. Dropping a lease resolves both of its events and reclaims the
//!    slot, so a forgotten lease cannot wedge a device wait or leak a slot.
//!  - Slot-reuse safety is on device. The IO command buffer for slot `s`,
//!    generation `g`, waits for `consume[s] >= g-1` before its loads, so it
//!    cannot overwrite bytes a consumer is still reading.
//!  - Generations per slot never decrease. Event values are never rewound.
//!
//! macOS aarch64 only, behind the `native` feature. Without it, every
//! constructor returns [`IoError::Unavailable`].

mod engine;
mod error;
mod ffi;
mod lease;
mod request;
mod source;

#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod bench;

pub use engine::{Engine, Geometry, Priority, SlotView};
pub use error::{IoError, RoundStatus};
pub use lease::{Lease, LeaseId, SyncPoint};
pub use request::{DeviceSourceConfig, Extent, PageTable};
pub use source::{DeviceSource, SelectStep};

/// Opaque `id<MTLBuffer>`, shared storage. The MLX seam is a documented
/// follow-up; v1 consumers bind this pointer in their own Metal encoders.
#[derive(Copy, Clone)]
pub struct MetalBuffer(pub(crate) *mut core::ffi::c_void);

impl MetalBuffer {
    /// Wrap a raw `id<MTLBuffer>` from the consumer's own Metal bridge.
    pub fn from_raw(ptr: *mut core::ffi::c_void) -> MetalBuffer {
        MetalBuffer(ptr)
    }
    #[allow(dead_code)] // read by the native harness only
    pub(crate) fn raw(&self) -> *mut core::ffi::c_void {
        self.0
    }
}

/// Opaque `id<MTLCommandBuffer>` owned by the consumer's own Metal code.
#[derive(Copy, Clone)]
pub struct GpuCmdBuf(pub(crate) *mut core::ffi::c_void);

impl GpuCmdBuf {
    /// Wrap a raw `id<MTLCommandBuffer>` from the consumer's own Metal bridge.
    pub fn from_raw(ptr: *mut core::ffi::c_void) -> GpuCmdBuf {
        GpuCmdBuf(ptr)
    }
    pub(crate) fn raw(&self) -> *mut core::ffi::c_void {
        self.0
    }
}
