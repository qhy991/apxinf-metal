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

pub use engine::{Engine, Geometry, SlotView};
pub use error::{IoError, RoundStatus};
pub use lease::{Lease, LeaseId, SyncPoint};
pub use request::{DeviceSourceConfig, Extent, PageTable};
pub use source::{DeviceSource, SelectStep};

/// Opaque `id<MTLBuffer>`, shared storage. The MLX seam is a documented
/// follow-up; v1 consumers bind this pointer in their own Metal encoders.
/// The pointer is read only through the `native`-gated bench module, so the
/// field and its accessor are `allow(dead_code)` on the stub build.
#[derive(Copy, Clone)]
pub struct MetalBuffer(#[allow(dead_code)] pub(crate) *mut core::ffi::c_void);

/// Opaque `id<MTLCommandBuffer>` owned by the consumer's own Metal code.
#[derive(Copy, Clone)]
pub struct GpuCmdBuf(#[allow(dead_code)] pub(crate) *mut core::ffi::c_void);

impl MetalBuffer {
    /// Raw opaque `id<MTLBuffer>` handle for FFI / backend integration.
    pub fn as_ptr(&self) -> *mut core::ffi::c_void {
        self.0
    }

    #[allow(dead_code)] // read by the native harness only
    pub(crate) fn raw(&self) -> *mut core::ffi::c_void {
        self.0
    }
}

impl GpuCmdBuf {
    /// Wrap a caller-owned `id<MTLCommandBuffer>` pointer.
    ///
    /// # Safety
    ///
    /// `raw` must be a valid `id<MTLCommandBuffer>` owned by the caller for the
    /// duration of any wait/signal encoding performed through this handle.
    pub unsafe fn from_raw(raw: *mut core::ffi::c_void) -> Self {
        Self(raw)
    }

    #[allow(dead_code)] // read by the native harness only
    pub(crate) fn raw(&self) -> *mut core::ffi::c_void {
        self.0
    }
}
