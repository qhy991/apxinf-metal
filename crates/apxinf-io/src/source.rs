//! The device-produced request channel: a GPU kernel writes a page-id list into
//! an engine-owned index buffer, a dedicated submitter thread turns it into the
//! same `encode_batch` the CPU path uses.

use std::cell::Cell;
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
            select_value: out.select_value,
            signalled: Cell::new(false),
        })
    }
}

/// One device-selected round. The consumer wires it into two command buffers.
pub struct SelectStep {
    lease: Option<Lease>,
    core: Arc<EngineCore>,
    slot: u32,
    generation: u64,
    select_value: u64,
    signalled: Cell<bool>,
}

impl SelectStep {
    /// Where the selection kernel writes `[u64 count][u64 page_id; capacity]`.
    /// Shared storage, so the submitter thread reads it after the signal.
    pub fn index_buffer(&self) -> MetalBuffer {
        MetalBuffer(unsafe { ffi::apx_io_source_index_buffer(self.core.handle(), self.slot) })
    }

    /// The consumer's selection command buffer signals this after writing count
    /// and ids; that signal wakes the submitter thread for this step.
    pub fn encode_signal(&self, gpu: crate::GpuCmdBuf) {
        self.signalled.set(true);
        unsafe {
            ffi::apx_io_source_encode_signal(self.core.handle(), gpu.raw(), self.select_value)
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
    pub fn recycle_on(mut self, gpu: crate::GpuCmdBuf) -> Result<(), IoError> {
        self.lease
            .take()
            .expect("step already recycled")
            .recycle_on(gpu)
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
        // A step whose selection never ran still holds a submitter-queue entry
        // the thread waits on; release it so later steps are not stalled. The
        // lease's own drop then resolves both of its events and reclaims the
        // slot.
        if !self.signalled.get() {
            unsafe { ffi::apx_io_source_abandon(self.core.handle(), self.select_value) };
        }
    }
}
