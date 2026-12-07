//! GPU helpers for the harness and probes. Queue, pipeline, buffer, and a
//! dispatch primitive over the engine's device. Not the consumer API.

use core::ffi::c_void;
use std::ptr;

use crate::engine::Engine;
use crate::error::IoError;
use crate::ffi;
use crate::{GpuCmdBuf, MetalBuffer};

pub struct Queue(*mut c_void);

impl Queue {
    pub fn command_buffer(&self) -> GpuCmdBuf {
        GpuCmdBuf(unsafe { ffi::apx_io_cmdbuf_new(self.0) })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        unsafe { ffi::apx_io_release(self.0) }
    }
}

pub struct Pipeline(*mut c_void);

impl Pipeline {
    pub(crate) fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { ffi::apx_io_release(self.0) }
    }
}

pub struct Buffer(*mut c_void);

impl Buffer {
    /// The buffer as the crate's opaque Metal buffer, for passing to kernels
    /// and the contents reader without exposing raw pointers on the public
    /// surface.
    pub fn metal_buffer(&self) -> MetalBuffer {
        MetalBuffer(self.0)
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { ffi::apx_io_release(self.0) }
    }
}

pub fn new_queue(engine: &Engine) -> Queue {
    Queue(unsafe { ffi::apx_io_gpu_queue_new(engine.handle()) })
}

/// Commit a command buffer the consumer built.
pub fn commit(cb: GpuCmdBuf) {
    unsafe { ffi::apx_io_cmdbuf_commit(cb.raw()) }
}

/// Block until a committed command buffer completes.
pub fn wait(cb: GpuCmdBuf) {
    unsafe { ffi::apx_io_cmdbuf_wait(cb.raw()) }
}

/// One bare MTLIO command buffer and one wait, bypassing the ring: the control
/// beside the engine. Elapsed seconds, or negative on failure.
pub fn raw_read(engine: &Engine, buffer: &Buffer, dst_offset: u64, file_offset: u64, len: u64) -> f64 {
    unsafe { ffi::apx_io_raw_read(engine.handle(), buffer.raw(), dst_offset, file_offset, len) }
}

pub fn compile_msl(engine: &Engine, source: &str, function: &str) -> Result<Pipeline, IoError> {
    let src = std::ffi::CString::new(source.as_bytes())
        .map_err(|_| IoError::Config("MSL source contains a NUL byte".into()))?;
    let fun = std::ffi::CString::new(function.as_bytes())
        .map_err(|_| IoError::Config("MSL function name contains a NUL byte".into()))?;
    let mut out: *mut c_void = ptr::null_mut();
    let rc = unsafe { ffi::apx_io_compile_msl(engine.handle(), src.as_ptr(), fun.as_ptr(), &mut out) };
    if rc != ffi::OK {
        return Err(ffi::error_from(rc));
    }
    if out.is_null() {
        return Err(IoError::Unavailable);
    }
    Ok(Pipeline(out))
}

pub fn new_buffer(engine: &Engine, bytes: u64) -> Buffer {
    Buffer(unsafe { ffi::apx_io_buffer_new(engine.handle(), bytes) })
}

/// A raw pointer to an engine-owned buffer's bytes (for example a slot view).
#[allow(dead_code)] // the bench itself uses only kernels; this is for callers
pub fn contents(buffer: MetalBuffer) -> *const u8 {
    unsafe { ffi::apx_io_buffer_contents(buffer.raw()) }
}

/// Encode one compute dispatch into `cb`. Buffers bind at indices `0..n`,
/// scalars follow at `n..`, matching the probe kernels' argument layout.
pub fn dispatch(
    cb: GpuCmdBuf,
    pipe: &Pipeline,
    buffers: &[MetalBuffer],
    scalars: &[u32],
    grid: [u64; 3],
    threadgroup: [u64; 3],
) {
    let mut ptrs: Vec<*mut c_void> = buffers.iter().map(|b| b.raw()).collect();
    unsafe {
        ffi::apx_io_dispatch(
            cb.raw(),
            pipe.raw(),
            ptrs.as_mut_ptr(),
            ptrs.len() as u32,
            scalars.as_ptr(),
            scalars.len() as u32,
            grid[0],
            grid[1],
            grid[2],
            threadgroup[0],
            threadgroup[1],
            threadgroup[2],
        );
    }
}
