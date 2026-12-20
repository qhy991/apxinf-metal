//! Cross-platform file-backed [`StorageBackend`] implementation (`mmap` +
//! positional reads).
//!
//! Serves as the default backend on non-Metal platforms (Linux, CUDA, HIP,
//! CPU) and as the fallback when `apxinf-io/native` is unavailable.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use apxinf_core::{MappedBuffer, StorageBackend, StorageError, StorageExtent};
use memmap2::Mmap;

/// Portable memory-mapped [`StorageBackend`] for local checkpoint files.
pub struct FileStorageBackend {
    mmap: Mmap,
    next_gen: AtomicU64,
}

impl FileStorageBackend {
    /// Open a local file and map it read-only.
    pub fn open(path: &Path) -> Result<Self, StorageError> {
        let file = File::open(path).map_err(|e| {
            StorageError::IoError(format!("failed to open {}: {e}", path.display()))
        })?;
        // Safety: The file is opened read-only and the mapping lives for the
        // lifetime of `FileStorageBackend`.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| {
                StorageError::IoError(format!("mmap failed for {}: {e}", path.display()))
            })?
        };
        Ok(Self {
            mmap,
            next_gen: AtomicU64::new(1),
        })
    }

    fn validate_range(&self, offset: u64, len: usize) -> Result<usize, StorageError> {
        let file_len = self.mmap.len() as u64;
        if offset > file_len || (len as u64) > file_len - offset {
            return Err(StorageError::InvalidAlignment(format!(
                "range [{offset}, {}) exceeds file length {file_len}",
                offset.saturating_add(len as u64)
            )));
        }
        usize::try_from(offset).map_err(|_| {
            StorageError::InvalidAlignment(format!("offset {offset} exceeds host address space"))
        })
    }

    /// Borrow a range from this read-only mapping without copying its contents.
    pub fn bytes(&self, offset: u64, len: usize) -> Result<&[u8], StorageError> {
        let start = self.validate_range(offset, len)?;
        Ok(&self.mmap[start..start + len])
    }

    /// Best-effort OS page-cache advise for a byte range.
    #[cfg(unix)]
    fn advise_willneed(&self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        // `memmap2::Mmap::advise_range` handles page-alignment requirements
        // gracefully; ignore advisory errors so prefetch remains non-fatal.
        let _ = self.mmap.advise_range(memmap2::Advice::WillNeed, start, len);
    }

    #[cfg(not(unix))]
    fn advise_willneed(&self, _start: usize, _len: usize) {}
}

impl StorageBackend for FileStorageBackend {
    fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    fn prefetch(&self, offset: u64, size: usize) -> Result<MappedBuffer, StorageError> {
        let start = self.validate_range(offset, size)?;
        self.advise_willneed(start, size);
        let ptr = unsafe { self.mmap.as_ptr().add(start) } as *const std::ffi::c_void;
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
        Ok(MappedBuffer {
            device_address: ptr,
            len: size,
            slot: 0,
            generation,
        })
    }

    fn prefetch_extents(&self, extents: &[StorageExtent]) -> Result<MappedBuffer, StorageError> {
        if extents.is_empty() {
            return Err(StorageError::InvalidAlignment(
                "prefetch_extents requires at least one extent".into(),
            ));
        }
        let mut first_ptr: *const std::ffi::c_void = std::ptr::null();
        let mut total_len = 0usize;
        for (idx, ext) in extents.iter().enumerate() {
            let len = usize::try_from(ext.len).map_err(|_| {
                StorageError::InvalidAlignment(format!("extent len {} exceeds usize", ext.len))
            })?;
            let start = self.validate_range(ext.file_offset, len)?;
            self.advise_willneed(start, len);
            if idx == 0 {
                first_ptr = unsafe { self.mmap.as_ptr().add(start) } as *const std::ffi::c_void;
            }
            total_len = total_len.saturating_add(len);
        }
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
        Ok(MappedBuffer {
            device_address: first_ptr,
            len: total_len,
            slot: 0,
            generation,
        })
    }

    fn read(&self, offset: u64, buffer: &mut [u8]) -> Result<usize, StorageError> {
        if buffer.is_empty() {
            return Ok(0);
        }
        buffer.copy_from_slice(self.bytes(offset, buffer.len())?);
        Ok(buffer.len())
    }

    fn map_buffer(&self, offset: u64, size: usize) -> Result<MappedBuffer, StorageError> {
        let start = self.validate_range(offset, size)?;
        let ptr = unsafe { self.mmap.as_ptr().add(start) } as *const std::ffi::c_void;
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
        Ok(MappedBuffer {
            device_address: ptr,
            len: size,
            slot: 0,
            generation,
        })
    }

    fn wait_lease(&self, _slot: u32, _generation: u64) -> Result<(), StorageError> {
        // Memory-mapped views are synchronously readable; nothing to wait on.
        Ok(())
    }

    fn cancel_lease(&self, _slot: u32, _generation: u64) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn file_storage_backend_read_map_and_bounds() {
        let payload: Vec<u8> = (0..4096usize).map(|i| (i % 251) as u8).collect();
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&payload).unwrap();
        tmp.flush().unwrap();

        let backend = FileStorageBackend::open(tmp.path()).unwrap();
        let dyn_backend: &dyn StorageBackend = &backend;
        assert_eq!(dyn_backend.file_len(), payload.len() as u64);

        let mut buf = vec![0u8; 512];
        assert_eq!(dyn_backend.read(1024, &mut buf).unwrap(), 512);
        assert_eq!(&buf[..], &payload[1024..1536]);

        let mapped = dyn_backend.map_buffer(128, 64).unwrap();
        assert!(!mapped.device_address.is_null());
        assert_eq!(mapped.len, 64);
        let slice = unsafe { std::slice::from_raw_parts(mapped.device_address as *const u8, 64) };
        assert_eq!(slice, &payload[128..192]);
        dyn_backend.wait_lease(mapped.slot, mapped.generation).unwrap();

        let err = dyn_backend.read(4090, &mut [0u8; 16]).unwrap_err();
        assert!(matches!(err, StorageError::InvalidAlignment(_)));
    }
}
