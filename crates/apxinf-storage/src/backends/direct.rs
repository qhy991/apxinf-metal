//! Page-cache-bypassing positional [`StorageBackend`] (`pread` + `F_NOCACHE`).
//!
//! Streaming MoE weights through `mmap` or buffered `pread` double-buffers
//! every read in the OS file cache alongside the caller's resident slot pool.
//! On macOS APFS, `F_NOCACHE` only bypasses the unified buffer cache reliably
//! when the file offset, transfer length, and destination pointer are 4 KiB
//! aligned; unaligned transfers fall back to a bounded 4 KiB-aligned scratch
//! buffer so cold loads do not leak gigabytes of dead file-backed pages.

use std::fs::File;
use std::path::Path;

use apxinf_core::{MappedBuffer, StorageBackend, StorageError, StorageExtent};

#[cfg(target_os = "macos")]
const ALIGN_4K: usize = 4096;
#[cfg(target_os = "macos")]
const BOUNCE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Unmapped, page-cache-bypassing positional [`StorageBackend`].
pub struct DirectFileBackend {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: std::sync::Mutex<File>,
    file_len: u64,
}

impl DirectFileBackend {
    /// Open a local file read-only with OS page-cache bypass hints enabled.
    pub fn open(path: &Path) -> Result<Self, StorageError> {
        let file = File::open(path).map_err(|e| {
            StorageError::IoError(format!("failed to open {}: {e}", path.display()))
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| {
                StorageError::IoError(format!("failed to stat {}: {e}", path.display()))
            })?
            .len();

        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            let fd = file.as_raw_fd();
            // Safety: valid open descriptor; F_NOCACHE and F_RDAHEAD take a single integer flag.
            unsafe {
                if libc::fcntl(fd, libc::F_NOCACHE, 1) == -1 {
                    let err = std::io::Error::last_os_error();
                    return Err(StorageError::IoError(format!(
                        "fcntl(F_NOCACHE) failed for {}: {err}",
                        path.display()
                    )));
                }
                // Advisory: ignore errors on filesystems that do not support F_RDAHEAD.
                let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
            }
        }

        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use std::os::fd::AsRawFd;
            // Safety: best-effort POSIX hint on a valid descriptor.
            unsafe {
                let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            }
        }

        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: std::sync::Mutex::new(file),
            file_len,
        })
    }

    fn validate_range(&self, offset: u64, len: usize) -> Result<(), StorageError> {
        if offset > self.file_len || (len as u64) > self.file_len - offset {
            return Err(StorageError::InvalidAlignment(format!(
                "range [{offset}, {}) exceeds file length {}",
                offset.saturating_add(len as u64),
                self.file_len
            )));
        }
        Ok(())
    }

    #[cfg(unix)]
    fn read_exact_at(&self, offset: u64, mut dst: &mut [u8]) -> Result<(), StorageError> {
        use std::os::unix::fs::FileExt;
        let mut pos = offset;
        while !dst.is_empty() {
            match self.file.read_at(dst, pos) {
                Ok(0) => {
                    return Err(StorageError::IoError(format!(
                        "unexpected EOF at offset {pos}"
                    )));
                }
                Ok(n) => {
                    pos += n as u64;
                    dst = &mut dst[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(StorageError::IoError(format!(
                        "pread failed at offset {pos}: {e}"
                    )));
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn read_aligned_bounce(&self, offset: u64, buffer: &mut [u8]) -> Result<(), StorageError> {
        use std::alloc::{alloc, dealloc, Layout};

        struct AlignedBuf {
            ptr: *mut u8,
            layout: Layout,
        }
        impl Drop for AlignedBuf {
            fn drop(&mut self) {
                // Safety: allocated with the same layout in `new`.
                unsafe { dealloc(self.ptr, self.layout) };
            }
        }

        let mask = (ALIGN_4K as u64) - 1;
        let max_aligned = (BOUNCE_CHUNK_BYTES + 2 * ALIGN_4K) & !(ALIGN_4K - 1);
        let layout = Layout::from_size_align(max_aligned, ALIGN_4K).map_err(|e| {
            StorageError::InvalidAlignment(format!("invalid bounce layout: {e}"))
        })?;
        // Safety: `max_aligned` is non-zero and `ALIGN_4K` is a power of two.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(StorageError::OutOfMemory);
        }
        let guard = AlignedBuf { ptr, layout };

        let mut done = 0usize;
        while done < buffer.len() {
            let chunk_len = (buffer.len() - done).min(BOUNCE_CHUNK_BYTES);
            let raw_off = offset + done as u64;
            let a_off = raw_off & !mask;
            let lead = (raw_off - a_off) as usize;
            let mut a_len = (lead + chunk_len + ALIGN_4K - 1) & !(ALIGN_4K - 1);
            let avail = (self.file_len - a_off) as usize;
            if a_len > avail {
                a_len = avail;
            }
            // Safety: `a_len <= max_aligned` and `guard.ptr` is uniquely owned here.
            let scratch = unsafe { std::slice::from_raw_parts_mut(guard.ptr, a_len) };
            self.read_exact_at(a_off, scratch)?;
            buffer[done..done + chunk_len].copy_from_slice(&scratch[lead..lead + chunk_len]);
            done += chunk_len;
        }
        Ok(())
    }
}

impl StorageBackend for DirectFileBackend {
    fn file_len(&self) -> u64 {
        self.file_len
    }

    fn prefetch(&self, _offset: u64, _size: usize) -> Result<MappedBuffer, StorageError> {
        Err(StorageError::Unavailable)
    }

    fn prefetch_extents(&self, _extents: &[StorageExtent]) -> Result<MappedBuffer, StorageError> {
        Err(StorageError::Unavailable)
    }

    fn read(&self, offset: u64, buffer: &mut [u8]) -> Result<usize, StorageError> {
        if buffer.is_empty() {
            self.validate_range(offset, 0)?;
            return Ok(0);
        }
        self.validate_range(offset, buffer.len())?;

        #[cfg(target_os = "macos")]
        {
            let mask = (ALIGN_4K as u64) - 1;
            let aligned = (offset & mask) == 0
                && (buffer.len() & (ALIGN_4K - 1)) == 0
                && ((buffer.as_ptr() as usize) & (ALIGN_4K - 1)) == 0;
            if aligned {
                self.read_exact_at(offset, buffer)?;
            } else {
                self.read_aligned_bounce(offset, buffer)?;
            }
            Ok(buffer.len())
        }

        #[cfg(all(unix, not(target_os = "macos")))]
        {
            self.read_exact_at(offset, buffer)?;
            Ok(buffer.len())
        }

        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut guard = self
                .file
                .lock()
                .map_err(|_| StorageError::BackendNotReady("file mutex poisoned".into()))?;
            guard
                .seek(SeekFrom::Start(offset))
                .map_err(|e| StorageError::IoError(format!("seek failed at {offset}: {e}")))?;
            guard
                .read_exact(buffer)
                .map_err(|e| StorageError::IoError(format!("read failed at {offset}: {e}")))?;
            Ok(buffer.len())
        }
    }

    fn map_buffer(&self, _offset: u64, _size: usize) -> Result<MappedBuffer, StorageError> {
        Err(StorageError::Unavailable)
    }

    fn wait_lease(&self, _slot: u32, _generation: u64) -> Result<(), StorageError> {
        Ok(())
    }

    fn cancel_lease(&self, _slot: u32, _generation: u64) -> Result<(), StorageError> {
        Ok(())
    }
}
