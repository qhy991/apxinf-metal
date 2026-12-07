//! The lease, its consuming fates, the on-device sync point, and `Drop`.

use std::sync::Arc;

use crate::engine::EngineCore;
use crate::error::IoError;
use crate::ffi::{self, ApxIoLease};
use crate::GpuCmdBuf;

/// An identifying, copyable handle to a lease's slot and generation. Read-only
/// queries ([`crate::Engine::round_status`], [`crate::Engine::lease_error`]) can
/// be made through this after the owning [`Lease`] has been consumed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LeaseId {
    pub slot: u32,
    pub generation: u64,
}

/// A lease on ring slot `slot` for generation `generation`. The extents for
/// that generation are in the slot before `fill[slot]` reaches `generation`.
///
/// Move-only (not `Copy`: a `Drop` impl and `Copy` cannot coexist in Rust). The
/// two consuming fates, `wait` and `recycle_on`, take `self`, so a lease cannot
/// be both waited and recycled from one binding. An unconsumed drop resolves
/// both of the lease's events and reclaims the slot, so a forgotten lease can
/// neither wedge an encoded device wait nor strand a slot.
pub struct Lease {
    core: Arc<EngineCore>,
    slot: u32,
    generation: u64,
    consumed: bool,
}

impl Lease {
    pub(crate) fn new(core: Arc<EngineCore>, slot: u32, generation: u64) -> Lease {
        Lease {
            core,
            slot,
            generation,
            consumed: false,
        }
    }

    pub fn slot(&self) -> u32 {
        self.slot
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn id(&self) -> LeaseId {
        LeaseId {
            slot: self.slot,
            generation: self.generation,
        }
    }

    fn as_ffi(&self) -> ApxIoLease {
        ApxIoLease {
            slot: self.slot,
            generation: self.generation,
        }
    }

    /// The on-device wait, encodable before any IO exists. Clone freely; several
    /// command buffers may wait on one fill.
    pub fn awaits(&self) -> SyncPoint {
        SyncPoint {
            core: self.core.clone(),
            slot: self.slot,
            generation: self.generation,
        }
    }

    /// Block the CPU until this generation completed, then release. Consumes.
    pub fn wait(mut self) -> Result<(), IoError> {
        self.consumed = true;
        let rc = unsafe { ffi::apx_io_lease_wait(self.core.handle(), self.as_ffi()) };
        if rc == ffi::OK {
            Ok(())
        } else {
            Err(ffi::error_from(rc))
        }
    }

    /// Encode the release at the tail of the consumer's command buffer; the
    /// slot returns to the ring when that buffer completes. Consumes.
    pub fn recycle_on(mut self, gpu: GpuCmdBuf) -> Result<(), IoError> {
        self.consumed = true;
        unsafe { ffi::apx_io_encode_signal(self.core.handle(), gpu.raw(), self.as_ffi(), 1) };
        Ok(())
    }

    /// Best-effort cancel; signals both events so nothing wedges. Consumes.
    pub fn cancel(mut self) -> Result<(), IoError> {
        self.consumed = true;
        let mut reclaimed: i32 = 0;
        let rc = unsafe { ffi::apx_io_cancel(self.core.handle(), self.as_ffi(), &mut reclaimed) };
        if rc == ffi::OK {
            Ok(())
        } else {
            Err(ffi::error_from(rc))
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.consumed {
            return;
        }
        let mut reclaimed: i32 = 0;
        unsafe {
            ffi::apx_io_cancel(
                self.core.handle(),
                ApxIoLease {
                    slot: self.slot,
                    generation: self.generation,
                },
                &mut reclaimed,
            )
        };
    }
}

impl core::fmt::Debug for Lease {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Lease")
            .field("slot", &self.slot)
            .field("generation", &self.generation)
            .field("consumed", &self.consumed)
            .finish()
    }
}

/// An opaque on-device dependency: an event plus a value. A domain type, not a
/// transport type. The consumer says "wait here" and "release here" and never
/// names the event or the value.
#[derive(Clone)]
pub struct SyncPoint {
    core: Arc<EngineCore>,
    slot: u32,
    generation: u64,
}

impl SyncPoint {
    fn as_ffi(&self) -> ApxIoLease {
        ApxIoLease {
            slot: self.slot,
            generation: self.generation,
        }
    }
    pub fn encode_wait(&self, gpu: GpuCmdBuf) {
        unsafe { ffi::apx_io_encode_wait(self.core.handle(), gpu.raw(), self.as_ffi()) };
    }
    pub fn encode_signal(&self, gpu: GpuCmdBuf) {
        unsafe { ffi::apx_io_encode_signal(self.core.handle(), gpu.raw(), self.as_ffi(), 0) };
    }
}
