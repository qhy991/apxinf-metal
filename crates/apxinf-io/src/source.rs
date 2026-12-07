//! The device-produced request channel: a GPU kernel writes a page-id list into
//! an engine-owned index buffer, a dedicated submitter thread turns it into the
//! same `encode_batch` the CPU path uses.

use std::sync::Arc;

use crate::engine::{EngineCore, SlotView};
use crate::error::IoError;
use crate::ffi::{self, ApxIoStep};
use crate::lease::{Lease, SyncPoint};
use crate::MetalBuffer;

/// Reads a GPU-written page-id list and turns it into loads, on a dedicated
/// submitter thread. Owns its own index buffers; the ring it leases from is the
/// engine's, shared with CPU submits through the same slot-lease path.
pub struct DeviceSource {
    core: Arc<EngineCore>,
}

impl DeviceSource {
    pub(crate) fn new(core: Arc<EngineCore>) -> DeviceSource {
        DeviceSource { core }
    }

    /// Lease the next step. Blocks only when the ring has no free slot, which
    /// bounds how far selection may run ahead of compute. Never blocks for data.
    pub fn next_step(&mut self) -> Result<SelectStep, IoError> {
        let mut out = ApxIoStep::default();
        let rc = unsafe { ffi::apx_io_source_next_step(self.core.handle(), &mut out) };
        if rc != ffi::OK {
            return Err(ffi::error_from(rc));
        }
        Ok(SelectStep {
            lease: Some(Lease::new(self.core.clone(), out.slot, out.generation)),
            core: self.core.clone(),
            slot: out.slot,
            generation: out.generation,
            signalled: false,
        })
    }
}

/// One device-selected round. The consumer wires it into two command buffers.
pub struct SelectStep {
    lease: Option<Lease>,
    core: Arc<EngineCore>,
    slot: u32,
    generation: u64,
    signalled: bool,
}

impl SelectStep {
    /// Where the selection kernel writes `[u64 count][u64 page_id; capacity]`.
    /// Shared storage, so the submitter thread reads it after the signal.
    pub fn index_buffer(&self) -> MetalBuffer {
        MetalBuffer(unsafe { ffi::apx_io_source_index_buffer(self.core.handle(), self.slot) })
    }

    /// The consumer's selection command buffer signals this after writing count
    /// and ids; that signal wakes the submitter thread for this step.
    pub fn encode_signal(&mut self, gpu: crate::GpuCmdBuf) {
        self.signalled = true;
        unsafe {
            ffi::apx_io_source_encode_signal(self.core.handle(), gpu.raw(), self.slot, self.generation)
        };
    }

    /// The fill wait for the attention command buffer, encodable immediately.
    pub fn awaits(&self) -> SyncPoint {
        self.lease
            .as_ref()
            .expect("step already recycled")
            .awaits()
    }

    /// The slot buffer the pages land in, page `k` at offset `k * page_bytes`.
    pub fn slot_view(&self) -> SlotView {
        SlotView {
            buffer: MetalBuffer(unsafe { ffi::apx_io_slot_buffer(self.core.handle(), self.slot) }),
            slot_bytes: self.core.geometry().slot_bytes,
        }
    }

    /// Encode the release at the tail of the attention command buffer. Consumes.
    ///
    /// A step whose selection signal was never encoded cannot be recycled: the
    /// submitter has not loaded anything, and consuming the lease here would
    /// leave its queue entry unreleased, wedging every later step behind it.
    /// Call [`SelectStep::check_recyclable`] first to keep the step on error.
    pub fn recycle_on(mut self, gpu: crate::GpuCmdBuf) -> Result<(), IoError> {
        self.check_recyclable()?;
        self.lease
            .take()
            .expect("step already recycled")
            .recycle_on(gpu)
    }

    /// Whether the step may be recycled. The consuming [`SelectStep::recycle_on`]
    /// runs this same check and returns its error, but consuming the step; call
    /// this first when an error should leave the step to drop instead.
    pub fn check_recyclable(&self) -> Result<(), IoError> {
        if self.lease.is_none() {
            return Err(IoError::Config("step already recycled".into()));
        }
        if !self.signalled {
            return Err(IoError::Config(
                "recycle_on on a step whose selection signal was never encoded".into(),
            ));
        }
        Ok(())
    }

    pub fn id(&self) -> crate::lease::LeaseId {
        crate::lease::LeaseId {
            slot: self.slot,
            generation: self.generation,
        }
    }
}

impl Drop for SelectStep {
    fn drop(&mut self) {
        // A step that never reached its consuming fate always releases the
        // submitter's queue entry, whether or not the signal was encoded: the
        // selection command buffer may have been built and dropped without ever
        // being committed, and nothing but a CPU bump can wake the submitter
        // from that entry. The native cancel does it once, so no `signalled`
        // branch belongs here.
        if self.lease.is_some() {
            unsafe {
                ffi::apx_io_source_abandon(self.core.handle(), self.slot, self.generation)
            };
        }
    }
}
