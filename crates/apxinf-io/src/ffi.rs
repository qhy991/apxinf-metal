//! The C seam. Header `native/bridge.h` is the ABI; this module declares it on
//! the native build and provides error-returning shims everywhere else, so the
//! rest of the crate calls one set of names and stays platform-agnostic.

use core::ffi::{c_char, c_void};

use crate::error::IoError;

/// Opaque native engine, owned by Rust.
pub type Handle = *mut c_void;

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct ApxIoExtent {
    pub file_offset: u64,
    pub dst_offset: u64,
    pub len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct ApxIoLease {
    pub slot: u32,
    pub generation: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct ApxIoStep {
    pub slot: u32,
    pub generation: u64,
    pub select_value: u64,
}

pub const OK: i32 = 0;
pub const UNAVAILABLE: i32 = 1;
pub const OPEN: i32 = 2;
pub const INVALID_EXTENT: i32 = 3;
pub const DEVICE: i32 = 4;
pub const CANCELLED: i32 = 5;
pub const CONFIG: i32 = 6;

#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    pub fn apx_io_error() -> *const c_char;
    pub fn apx_io_engine_open(
        path: *const c_char,
        slot_bytes: u64,
        slot_count: u32,
        max_loads: u32,
        priority: i32,
        out_file_len: *mut u64,
        out: *mut Handle,
    ) -> i32;
    pub fn apx_io_engine_free(e: Handle);
    pub fn apx_io_submit(e: Handle, extents: *const ApxIoExtent, n: usize, out: *mut ApxIoLease) -> i32;
    pub fn apx_io_round_status(e: Handle, l: ApxIoLease) -> i32;
    pub fn apx_io_lease_error(e: Handle, l: ApxIoLease, out_msg: *mut *const c_char) -> i32;
    pub fn apx_io_lease_wait(e: Handle, l: ApxIoLease) -> i32;
    pub fn apx_io_cancel(e: Handle, l: ApxIoLease, out_reclaimed: *mut i32) -> i32;
    pub fn apx_io_reset(e: Handle) -> i32;
    pub fn apx_io_slot_buffer(e: Handle, slot: u32) -> *mut c_void;
    pub fn apx_io_encode_wait(e: Handle, cb: *mut c_void, l: ApxIoLease);
    pub fn apx_io_encode_signal(e: Handle, cb: *mut c_void, l: ApxIoLease, consume: i32);
    pub fn apx_io_bind_source(
        e: Handle,
        capacity: u32,
        page_base: u64,
        page_bytes: u64,
        out: *mut Handle,
    ) -> i32;
    pub fn apx_io_source_next_step(e: Handle, out: *mut ApxIoStep) -> i32;
    pub fn apx_io_source_index_buffer(e: Handle, slot: u32) -> *mut c_void;
    pub fn apx_io_source_encode_signal(e: Handle, cb: *mut c_void, select_value: u64);
    pub fn apx_io_source_abandon(e: Handle, select_value: u64);
    pub fn apx_io_gpu_queue_new(e: Handle) -> *mut c_void;
    pub fn apx_io_cmdbuf_new(q: *mut c_void) -> *mut c_void;
    pub fn apx_io_cmdbuf_commit(cb: *mut c_void);
    pub fn apx_io_cmdbuf_wait(cb: *mut c_void);
    pub fn apx_io_compile_msl(e: Handle, src: *const c_char, f: *const c_char, out: *mut *mut c_void) -> i32;
    pub fn apx_io_buffer_new(e: Handle, bytes: u64) -> *mut c_void;
    pub fn apx_io_buffer_contents(b: *mut c_void) -> *const u8;
    pub fn apx_io_release(obj: *mut c_void);
    pub fn apx_io_dispatch(
        cb: *mut c_void,
        pipe: *mut c_void,
        buffers: *mut *mut c_void,
        n_buffers: u32,
        scalars: *const u32,
        n_scalars: u32,
        gx: u64,
        gy: u64,
        gz: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    pub fn apx_io_raw_read(
        e: Handle,
        buffer: *mut c_void,
        dst_offset: u64,
        file_offset: u64,
        len: u64,
    ) -> f64;
}

#[cfg(not(all(feature = "native", target_os = "macos", target_arch = "aarch64")))]
#[allow(dead_code)]
mod stub {
    use super::*;

    static MESSAGE: &[u8] = b"apxinf-io: native feature unavailable\0";

    #[no_mangle]
    pub unsafe extern "C" fn apx_io_error() -> *const c_char {
        MESSAGE.as_ptr() as *const c_char
    }
    pub unsafe extern "C" fn apx_io_engine_open(
        _path: *const c_char,
        _slot_bytes: u64,
        _slot_count: u32,
        _max_loads: u32,
        _priority: i32,
        _out_file_len: *mut u64,
        _out: *mut Handle,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_engine_free(_e: Handle) {}
    pub unsafe extern "C" fn apx_io_submit(
        _e: Handle,
        _extents: *const ApxIoExtent,
        _n: usize,
        _out: *mut ApxIoLease,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_round_status(_e: Handle, _l: ApxIoLease) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_lease_error(
        _e: Handle,
        _l: ApxIoLease,
        _out_msg: *mut *const c_char,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_lease_wait(_e: Handle, _l: ApxIoLease) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_cancel(_e: Handle, _l: ApxIoLease, _out_reclaimed: *mut i32) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_reset(_e: Handle) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_slot_buffer(_e: Handle, _slot: u32) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe extern "C" fn apx_io_encode_wait(_e: Handle, _cb: *mut c_void, _l: ApxIoLease) {}
    pub unsafe extern "C" fn apx_io_encode_signal(_e: Handle, _cb: *mut c_void, _l: ApxIoLease, _consume: i32) {}
    pub unsafe extern "C" fn apx_io_bind_source(
        _e: Handle,
        _capacity: u32,
        _page_base: u64,
        _page_bytes: u64,
        _out: *mut Handle,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_source_next_step(_e: Handle, _out: *mut ApxIoStep) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_source_index_buffer(_e: Handle, _slot: u32) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe extern "C" fn apx_io_source_encode_signal(_e: Handle, _cb: *mut c_void, _select_value: u64) {}
    pub unsafe extern "C" fn apx_io_source_abandon(_e: Handle, _select_value: u64) {}
    pub unsafe extern "C" fn apx_io_gpu_queue_new(_e: Handle) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe extern "C" fn apx_io_cmdbuf_new(_q: *mut c_void) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe extern "C" fn apx_io_cmdbuf_commit(_cb: *mut c_void) {}
    pub unsafe extern "C" fn apx_io_cmdbuf_wait(_cb: *mut c_void) {}
    pub unsafe extern "C" fn apx_io_compile_msl(
        _e: Handle,
        _src: *const c_char,
        _f: *const c_char,
        _out: *mut *mut c_void,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe extern "C" fn apx_io_buffer_new(_e: Handle, _bytes: u64) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe extern "C" fn apx_io_buffer_contents(_b: *mut c_void) -> *const u8 {
        core::ptr::null()
    }
    pub unsafe extern "C" fn apx_io_release(_obj: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "C" fn apx_io_dispatch(
        _cb: *mut c_void,
        _pipe: *mut c_void,
        _buffers: *mut *mut c_void,
        _n_buffers: u32,
        _scalars: *const u32,
        _n_scalars: u32,
        _gx: u64,
        _gy: u64,
        _gz: u64,
        _tx: u64,
        _ty: u64,
        _tz: u64,
    ) {
    }
    pub unsafe extern "C" fn apx_io_raw_read(
        _e: Handle,
        _buffer: *mut c_void,
        _dst_offset: u64,
        _file_offset: u64,
        _len: u64,
    ) -> f64 {
        -1.0
    }
}

#[cfg(not(all(feature = "native", target_os = "macos", target_arch = "aarch64")))]
pub use stub::*;

/// The message of the last failure, or an empty string.
pub fn last_error() -> String {
    cstr(unsafe { apx_io_error() })
}

/// Decode a C string returned by the native half; empty when null.
pub fn cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { core::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }
}

/// Map a native return code to an [`IoError`], pulling the message when the code
/// carries one.
pub fn error_from(code: i32) -> IoError {
    match code {
        UNAVAILABLE => IoError::Unavailable,
        OPEN => IoError::Open(last_error()),
        INVALID_EXTENT => IoError::InvalidExtent(last_error()),
        DEVICE => IoError::Device(last_error()),
        CONFIG => IoError::Config(last_error()),
        CANCELLED => IoError::Cancelled,
        _ => IoError::Unavailable,
    }
}
