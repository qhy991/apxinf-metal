//! Storage semantic layer over concrete asynchronous I/O engines.
//!
//! `apxinf-storage` bridges the backend-agnostic [`apxinf_core::StorageBackend`]
//! contract with concrete high-performance I/O engines:
//! - [`MetalStorageBackend`] wrapping `apxinf-io` (`MTLIOCommandQueue` ring +
//!   on-device `MTLSharedEvent` synchronization) on Apple Silicon macOS.
//! - [`FileStorageBackend`] (`mmap` + OS prefetch) as the portable default on
//!   all platforms.

use std::path::Path;
use std::sync::Arc;

pub mod backends;
#[cfg(feature = "expert-cache")]
pub mod experts;

pub use apxinf_core::{MappedBuffer, StorageBackend, StorageError, StorageExtent};
pub use apxinf_io::Geometry;
pub use backends::direct::DirectFileBackend;
pub use backends::file::FileStorageBackend;
pub use backends::metal::MetalStorageBackend;

/// Policy selecting which [`StorageBackend`] implementation to open for a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageKind {
    /// Prefer [`MetalStorageBackend`] when compiled with `metal-native` on
    /// Apple Silicon macOS and the file is non-empty, falling back cleanly to
    /// [`FileStorageBackend`] otherwise.
    #[default]
    Auto,
    /// Always use the portable [`FileStorageBackend`] (`mmap`).
    File,
    /// Use [`DirectFileBackend`] (`pread` with `F_NOCACHE` / 4 KiB-aligned
    /// bounce reads on macOS) to avoid double-buffering streamed weights in the
    /// OS page cache.
    Direct,
    /// Require [`MetalStorageBackend`] (`apxinf-io` `MTLIOCommandQueue`);
    /// returns [`StorageError::Unavailable`] if native Metal I/O is not active.
    Metal(Geometry),
}

/// Default `apxinf-io` ring geometry used by [`StorageKind::Auto`] when opening
/// checkpoint files through [`MetalStorageBackend`]: 4 MiB slots (measured at
/// 94% of SSD ceiling in `apxinf-io` probes), double-buffered.
pub const DEFAULT_METAL_GEOMETRY: Geometry = Geometry {
    slot_bytes: 4 * 1024 * 1024,
    slot_count: 2,
    max_loads_per_batch: 64,
};

/// Open a [`StorageBackend`] for `path` according to `kind`.
pub fn open_storage(
    path: &Path,
    kind: StorageKind,
) -> Result<Arc<dyn StorageBackend>, StorageError> {
    match kind {
        StorageKind::File => Ok(Arc::new(FileStorageBackend::open(path)?)),
        StorageKind::Direct => Ok(Arc::new(DirectFileBackend::open(path)?)),
        StorageKind::Metal(geometry) => Ok(Arc::new(MetalStorageBackend::open(path, geometry)?)),
        StorageKind::Auto => {
            #[cfg(all(feature = "metal-native", target_os = "macos", target_arch = "aarch64"))]
            {
                if let Ok(metal) = MetalStorageBackend::open(path, DEFAULT_METAL_GEOMETRY) {
                    return Ok(Arc::new(metal));
                }
            }
            Ok(Arc::new(FileStorageBackend::open(path)?))
        }
    }
}

/// Factory closure type for opening one [`StorageBackend`] per shard file.
pub type StorageOpener = Arc<dyn Fn(&Path) -> Result<Arc<dyn StorageBackend>, StorageError> + Send + Sync>;

/// Build a reusable [`StorageOpener`] bound to a [`StorageKind`].
pub fn opener_for(kind: StorageKind) -> StorageOpener {
    Arc::new(move |path: &Path| open_storage(path, kind))
}
