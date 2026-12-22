//! Preallocated MLX slot buffers and 4 KiB-aligned `F_NOCACHE` positional I/O.
//!
//! Streaming large MoE checkpoints through `MTLIOCommandQueue` or buffered reads
//! double-buffers weight bytes in the OS file cache alongside any resident pool.
//! [`DirectFiles`] opens shards with `F_NOCACHE` + `F_RDAHEAD=0` and uses a
//! 4 KiB-aligned bounce buffer for unaligned SafeTensors offsets so cold reads do
//! not bloat file-backed memory. [`SlotArray`] preallocates a `[capacity, ...]`
//! unified-memory MLX array whose disjoint victim slots can be overwritten in
//! place while Metal executes read-only kernels against disjoint resident slots.

use super::{check, count, dims, error, ffi, file_rows::FileRows, Array, MlxDType, Stream};
use apxinf_core::{Error, Result};
use std::{collections::HashSet, ffi::CString, os::unix::ffi::OsStrExt, path::PathBuf, ptr};

/// Default concurrent reader lanes for direct positional reads.
pub const DEFAULT_DIRECT_IO_LANES: usize = 4;

/// Query Metal's `recommendedMaxWorkingSetSize` on the default Apple GPU.
pub fn recommended_working_set_size() -> Result<usize> {
    let mut bytes = 0usize;
    check(unsafe { ffi::apx_mlx_recommended_working_set_size(&mut bytes) })?;
    Ok(bytes)
}

/// Query total host unified physical memory in bytes.
pub fn physical_memory_size() -> Result<usize> {
    let mut bytes = 0usize;
    check(unsafe { ffi::apx_mlx_physical_memory_size(&mut bytes) })?;
    Ok(bytes)
}

/// Preallocated `[capacity, ...]` MLX array backed by a whole unified-memory
/// Metal buffer. Disjoint slots may be populated in place via [`DirectFiles::fill_slots`]
/// after prior GPU consumers of those slots have drained.
pub struct SlotArray {
    array: Array,
    host_ptr: *mut u8,
    capacity: usize,
    row_stride: usize,
}

impl SlotArray {
    /// Allocate an uninitialized `[capacity, ...row_shape]` array in MLX unified
    /// memory. Every slot occupies `row_stride` contiguous bytes.
    pub fn alloc(
        stream: &Stream,
        capacity: usize,
        row_shape: &[usize],
        dtype: MlxDType,
    ) -> Result<Self> {
        if stream.metal_index() != Some(0)
            || capacity == 0
            || row_shape.is_empty()
            || row_shape.len() >= 32
            || row_shape.contains(&0)
            || dtype == MlxDType::Bool
        {
            return Err(Error::Contract(
                "invalid slot array stream, capacity, shape or dtype",
            ));
        }
        let mut full_shape = Vec::with_capacity(1 + row_shape.len());
        full_shape.push(capacity);
        full_shape.extend_from_slice(row_shape);
        let shape_i32 = dims(&full_shape)?;
        let row_stride = count(row_shape)?
            .checked_mul(dtype.size_in_bytes())
            .ok_or(Error::Contract("slot row stride overflow"))?;
        let total_bytes = row_stride
            .checked_mul(capacity)
            .ok_or(Error::Contract("slot total size overflow"))?;
        let mut raw = ptr::null_mut();
        let mut host_ptr = ptr::null_mut();
        // SAFETY: `apx_mlx_slot_alloc` creates an owned MLX array backed by a
        // whole zero-offset Metal shared buffer and returns its raw host pointer.
        // The pointer remains valid for the lifetime of `self.array` because
        // `self.array` is never mutated structurally or reallocated.
        let array = unsafe {
            check(ffi::apx_mlx_slot_alloc(
                shape_i32.as_ptr(),
                shape_i32.len(),
                dtype as i32,
                total_bytes,
                &mut raw,
                &mut host_ptr,
            ))?;
            Array::own(stream.clone(), raw)?
        };
        Ok(Self {
            array,
            host_ptr,
            capacity,
            row_stride,
        })
    }

    pub fn array(&self) -> &Array {
        &self.array
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Copy raw bytes out of `slot` into `dst` (used when demoting an evicted
    /// L1 slot into an exclusive host-RAM L2 cache).
    ///
    /// Caller guarantees no in-flight GPU command is mutating `slot`.
    pub fn read_slot_into(&self, slot: usize, dst: &mut [u8]) -> Result<()> {
        if slot >= self.capacity || dst.len() != self.row_stride {
            return Err(Error::Contract("slot read index or length mismatch"));
        }
        // SAFETY: `slot < self.capacity` and `dst.len() == self.row_stride`.
        unsafe {
            ptr::copy_nonoverlapping(
                self.host_ptr.add(slot * self.row_stride),
                dst.as_mut_ptr(),
                self.row_stride,
            );
        }
        Ok(())
    }

    /// Copy raw bytes from `src` into `slot` (used when promoting an L2 hit
    /// into a disjoint L1 victim slot).
    ///
    /// Caller guarantees no in-flight GPU command is reading or writing `slot`.
    pub fn write_slot_from(&self, slot: usize, src: &[u8]) -> Result<()> {
        if slot >= self.capacity || src.len() != self.row_stride {
            return Err(Error::Contract("slot write index or length mismatch"));
        }
        // SAFETY: `slot < self.capacity` and `src.len() == self.row_stride`.
        unsafe {
            ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.host_ptr.add(slot * self.row_stride),
                self.row_stride,
            );
        }
        Ok(())
    }

    /// Exchange raw bytes between `slot` and `other` in place without allocating
    /// a full-row temporary buffer.
    ///
    /// Caller guarantees no in-flight GPU command is reading or writing `slot`.
    pub fn swap_slot_with(&self, slot: usize, other: &mut [u8]) -> Result<()> {
        if slot >= self.capacity || other.len() != self.row_stride {
            return Err(Error::Contract("slot swap index or length mismatch"));
        }
        // SAFETY: `slot < self.capacity` and `other.len() == self.row_stride`;
        // `self.host_ptr` is a distinct Metal allocation that cannot alias `other`.
        let slot_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_ptr.add(slot * self.row_stride),
                self.row_stride,
            )
        };
        slot_slice.swap_with_slice(other);
        Ok(())
    }

    /// Expose the whole backing buffer as a read-only byte slice (for sequential
    /// serialization into a persistent L3 cache). Caller guarantees no in-flight
    /// GPU writer mutates this allocation.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.host_ptr` covers `self.capacity * self.row_stride` bytes
        // for the lifetime of `self.array`.
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.capacity * self.row_stride) }
    }
}

/// One row read from an immutable shard file into one slot of a [`SlotArray`].
pub struct SlotWrite<'a> {
    pub tensor: &'a FileRows,
    pub source_row: u32,
    pub target: &'a SlotArray,
    pub target_slot: usize,
}

/// One raw byte-offset read into one slot of a [`SlotArray`] (used for 4 KiB-aligned
/// L3 NVMe cache reads directly into unified Metal memory without bounce copies).
pub struct SlotExtentRead<'a> {
    pub file: usize,
    pub source_offset: usize,
    pub target: &'a SlotArray,
    pub target_slot: usize,
}

/// `F_NOCACHE` positional writer for persisting 4 KiB-aligned cache records to
/// local NVMe without polluting the OS page cache.
pub struct DirectWriter {
    raw: ffi::Handle,
    capacity: usize,
}

// SAFETY: `DirectWriter` wraps a POSIX file descriptor accessed solely via
// positional `pwrite(2)` calls; moving it to a dedicated background writer
// thread is safe.
unsafe impl Send for DirectWriter {}

impl Drop for DirectWriter {
    fn drop(&mut self) {
        // SAFETY: sole owner; closed once on drop.
        unsafe { ffi::apx_mlx_direct_writer_free(self.raw) }
    }
}

impl DirectWriter {
    /// Open or create a sparse `F_NOCACHE` backing file sized to `capacity_bytes`.
    pub fn open(path: &std::path::Path, capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(Error::Contract("direct writer requires non-zero capacity"));
        }
        let cpath =
            CString::new(path.as_os_str().as_bytes()).map_err(|_| error("NUL in writer path"))?;
        let mut raw = ptr::null_mut();
        check(unsafe {
            ffi::apx_mlx_direct_writer_open(cpath.as_ptr(), capacity_bytes, &mut raw)
        })?;
        Ok(Self {
            raw,
            capacity: capacity_bytes,
        })
    }

    /// Write `src` at `offset` via `F_NOCACHE` `pwrite(2)`.
    pub fn pwrite_at(&self, offset: usize, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        if offset > self.capacity || src.len() > self.capacity - offset {
            return Err(Error::Contract(
                "direct write exceeds backing file capacity",
            ));
        }
        check(unsafe {
            ffi::apx_mlx_direct_writer_pwrite(self.raw, offset, src.as_ptr(), src.len())
        })
    }
}

/// Read-only `F_NOCACHE` file handles for direct 4 KiB-aligned shard reads.
pub struct DirectFiles {
    stream: Stream,
    raw: ffi::Handle,
    lengths: Vec<usize>,
}

impl Drop for DirectFiles {
    fn drop(&mut self) {
        // SAFETY: sole owner; no read outlives its synchronous call.
        unsafe { ffi::apx_mlx_direct_files_free(self.raw) }
    }
}

fn checked_row_stride(lengths: &[usize], tensor: &FileRows) -> Result<usize> {
    let &length = lengths
        .get(tensor.file)
        .ok_or(Error::Contract("unknown direct file index"))?;
    if tensor.shape.is_empty()
        || tensor.shape.len() > 32
        || tensor.shape.contains(&0)
        || tensor.dtype == MlxDType::Bool
    {
        return Err(Error::Contract("invalid file row shape or dtype"));
    }
    dims(&tensor.shape)?;
    let stride = count(&tensor.shape[1..])?
        .checked_mul(tensor.dtype.size_in_bytes())
        .ok_or(Error::Contract("file row stride overflow"))?;
    if tensor.offset > length || tensor.shape[0] > (length - tensor.offset) / stride {
        return Err(Error::Contract("row tensor exceeds file length"));
    }
    Ok(stride)
}

impl DirectFiles {
    /// Open immutable shard files with `F_NOCACHE` and `F_RDAHEAD=0`.
    pub fn open(stream: &Stream, paths: &[PathBuf]) -> Result<Self> {
        Self::open_with_cache(stream, paths, true)
    }

    /// Open immutable shard files with `F_RDAHEAD=0` and optional `F_NOCACHE`.
    pub fn open_with_cache(stream: &Stream, paths: &[PathBuf], nocache: bool) -> Result<Self> {
        if stream.metal_index() != Some(0) || paths.is_empty() {
            return Err(Error::Contract(
                "direct I/O needs Metal device 0 and input files",
            ));
        }
        let mut lengths = Vec::with_capacity(paths.len());
        let mut names = Vec::with_capacity(paths.len());
        for path in paths {
            let metadata = path.metadata()?;
            if !metadata.is_file() {
                return Err(Error::Contract("direct I/O requires regular files"));
            }
            lengths.push(metadata.len() as usize);
            names.push(
                CString::new(path.as_os_str().as_bytes()).map_err(|_| error("NUL in file path"))?,
            );
        }
        let ptrs: Vec<_> = names.iter().map(|s| s.as_ptr()).collect();
        let mut raw = ptr::null_mut();
        // SAFETY: all CStrings remain live throughout synchronous open.
        check(unsafe {
            ffi::apx_mlx_direct_files_open(ptrs.as_ptr(), ptrs.len(), i32::from(nocache), &mut raw)
        })?;
        Ok(Self {
            stream: stream.clone(),
            raw,
            lengths,
        })
    }

    /// Read leading-axis rows from each tensor into fresh MLX arrays using
    /// 4 KiB-aligned `F_NOCACHE` I/O (leaving zero dead OS page cache).
    pub fn read_rows(
        &self,
        tensors: &[FileRows],
        rows: &[u32],
        lanes: usize,
    ) -> Result<Vec<Array>> {
        if tensors.is_empty() || rows.is_empty() {
            return Err(Error::Contract("no file tensors or rows requested"));
        }
        let mut arrays = Vec::with_capacity(tensors.len());
        let mut reads = Vec::with_capacity(tensors.len().saturating_mul(rows.len()));
        for tensor in tensors {
            let stride = checked_row_stride(&self.lengths, tensor)?;
            if rows.iter().any(|&row| row as usize >= tensor.shape[0]) {
                return Err(Error::Contract("file row index out of range"));
            }
            let bytes = stride
                .checked_mul(rows.len())
                .ok_or(Error::Contract("gather size overflow"))?;
            let mut shape = dims(&tensor.shape)?;
            shape[0] = i32::try_from(rows.len()).map_err(|_| error("too many rows"))?;
            let mut raw = ptr::null_mut();
            let mut host_ptr = ptr::null_mut();
            // SAFETY: fresh uninitialized array never escapes before every byte
            // is written by `apx_mlx_direct_files_read`.
            unsafe {
                check(ffi::apx_mlx_slot_alloc(
                    shape.as_ptr(),
                    shape.len(),
                    tensor.dtype as i32,
                    bytes,
                    &mut raw,
                    &mut host_ptr,
                ))?;
                arrays.push(Array::own(self.stream.clone(), raw)?);
                for (dest, &row) in rows.iter().enumerate() {
                    reads.push(ffi::DirectRead {
                        file: tensor.file,
                        source_offset: tensor.offset + row as usize * stride,
                        bytes: stride,
                        dest_ptr: host_ptr.add(dest * stride),
                    });
                }
            }
        }
        reads.sort_unstable_by_key(|r| (r.file, r.source_offset));
        // SAFETY: all destinations are disjoint slices of owned `arrays`, which
        // stay live for the entire synchronous C read call.
        check(unsafe {
            ffi::apx_mlx_direct_files_read(self.raw, reads.as_ptr(), reads.len(), lanes)
        })?;
        Ok(arrays)
    }

    /// Read leading-axis rows from each tensor into fresh [`SlotArray`]s so
    /// callers can both compute on them on GPU and copy hot rows into an
    /// exclusive host-RAM L2 cache without an extra MLX readback sync.
    pub fn read_rows_as_slots(
        &self,
        tensors: &[FileRows],
        rows: &[u32],
        lanes: usize,
    ) -> Result<Vec<SlotArray>> {
        if tensors.is_empty() || rows.is_empty() {
            return Err(Error::Contract("no file tensors or rows requested"));
        }
        let mut pools = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            if tensor.shape.len() < 2 {
                return Err(Error::Contract("slot row read requires rank >= 2"));
            }
            pools.push(SlotArray::alloc(
                &self.stream,
                rows.len(),
                &tensor.shape[1..],
                tensor.dtype,
            )?);
        }
        let mut writes = Vec::with_capacity(tensors.len().saturating_mul(rows.len()));
        for (tensor, pool) in tensors.iter().zip(pools.iter()) {
            for (dest, &row) in rows.iter().enumerate() {
                writes.push(SlotWrite {
                    tensor,
                    source_row: row,
                    target: pool,
                    target_slot: dest,
                });
            }
        }
        self.fill_slots(&writes, lanes)?;
        Ok(pools)
    }

    /// Populate disjoint victim slots of preallocated [`SlotArray`]s in parallel.
    ///
    /// # Safety contract (enforced by caller)
    /// No in-flight GPU command buffer may read any `(target, target_slot)` listed
    /// in `writes`. Concurrent GPU reads against *other*, disjoint slots of the
    /// same `SlotArray` are safe because slots are distinct non-overlapping byte
    /// ranges and the subsequent GPU consumer is encoded only after this call returns.
    pub fn fill_slots(&self, writes: &[SlotWrite<'_>], lanes: usize) -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::with_capacity(writes.len());
        let mut reads = Vec::with_capacity(writes.len());
        for w in writes {
            let stride = checked_row_stride(&self.lengths, w.tensor)?;
            if (w.source_row as usize) >= w.tensor.shape[0] {
                return Err(Error::Contract("slot fill source row out of range"));
            }
            if w.target_slot >= w.target.capacity || stride != w.target.row_stride {
                return Err(Error::Contract("slot fill target slot or stride mismatch"));
            }
            if !seen.insert((w.target.host_ptr as usize, w.target_slot)) {
                return Err(Error::Contract("duplicate slot fill destination"));
            }
            let dest_offset = w
                .target_slot
                .checked_mul(stride)
                .ok_or(Error::Contract("slot destination offset overflow"))?;
            // SAFETY: `w.target_slot < w.target.capacity` and `stride == w.target.row_stride`,
            // so `host_ptr.add(dest_offset)..host_ptr.add(dest_offset + stride)` is
            // strictly in bounds and disjoint from every other entry in `reads`.
            let dest_ptr = unsafe { w.target.host_ptr.add(dest_offset) };
            reads.push(ffi::DirectRead {
                file: w.tensor.file,
                source_offset: w.tensor.offset + w.source_row as usize * stride,
                bytes: stride,
                dest_ptr,
            });
        }
        reads.sort_unstable_by_key(|r| (r.file, r.source_offset));
        // SAFETY: every destination pointer is validated in bounds and disjoint,
        // all `SlotArray`s are borrowed for the duration of this synchronous call.
        check(unsafe {
            ffi::apx_mlx_direct_files_read(self.raw, reads.as_ptr(), reads.len(), lanes)
        })?;
        Ok(())
    }

    /// Populate disjoint slots of preallocated [`SlotArray`]s directly from
    /// explicit byte offsets in open files (e.g. a 4 KiB-aligned L3 NVMe store).
    /// Large 4 KiB-aligned extents (> 2 MiB) are striped into 2 MiB sub-reads
    /// so even a single-expert decode miss saturates all NVMe I/O lanes.
    pub fn fill_slot_extents(&self, extents: &[SlotExtentRead<'_>], lanes: usize) -> Result<()> {
        const STRIPE_BYTES: usize = 2 * 1024 * 1024;
        const ALIGN_4K: usize = 4096;
        if extents.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::with_capacity(extents.len());
        let mut reads = Vec::with_capacity(extents.len() * 2);
        // Only split large >2 MiB extents into 2 MiB sub-reads when there are
        // fewer extents than `2 * lanes` (e.g. single-token decode with 1-2
        // misses); multi-expert verify batches already have plenty of distinct
        // extents to saturate all NVMe lanes with whole-extent `pread` calls.
        let want_stripe = lanes > 1 && extents.len() < lanes.saturating_mul(2);
        for ext in extents {
            let &file_len = self
                .lengths
                .get(ext.file)
                .ok_or(Error::Contract("unknown direct file index"))?;
            let stride = ext.target.row_stride;
            if ext.target_slot >= ext.target.capacity
                || ext.source_offset > file_len
                || stride > file_len - ext.source_offset
            {
                return Err(Error::Contract("slot extent read out of bounds"));
            }
            if !seen.insert((ext.target.host_ptr as usize, ext.target_slot)) {
                return Err(Error::Contract("duplicate slot extent destination"));
            }
            let dest_offset = ext
                .target_slot
                .checked_mul(stride)
                .ok_or(Error::Contract("slot destination offset overflow"))?;
            // SAFETY: bounds and disjointness validated above.
            let dest_ptr = unsafe { ext.target.host_ptr.add(dest_offset) };
            let can_stripe = want_stripe
                && stride > STRIPE_BYTES
                && ext.source_offset.is_multiple_of(ALIGN_4K)
                && stride.is_multiple_of(ALIGN_4K)
                && (dest_ptr as usize).is_multiple_of(ALIGN_4K);
            if can_stripe {
                let mut off = 0usize;
                while off < stride {
                    let chunk = STRIPE_BYTES.min(stride - off);
                    // SAFETY: `off + chunk <= stride`, within the validated disjoint slot.
                    let ptr = unsafe { dest_ptr.add(off) };
                    reads.push(ffi::DirectRead {
                        file: ext.file,
                        source_offset: ext.source_offset + off,
                        bytes: chunk,
                        dest_ptr: ptr,
                    });
                    off += chunk;
                }
            } else {
                reads.push(ffi::DirectRead {
                    file: ext.file,
                    source_offset: ext.source_offset,
                    bytes: stride,
                    dest_ptr,
                });
            }
        }
        reads.sort_unstable_by_key(|r| (r.file, r.source_offset));
        check(unsafe {
            ffi::apx_mlx_direct_files_read(self.raw, reads.as_ptr(), reads.len(), lanes)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_row_stride_validates_bounds() -> Result<()> {
        let lengths = [4096usize];
        let ok = FileRows {
            file: 0,
            offset: 13,
            shape: vec![4, 16, 16],
            dtype: MlxDType::U8,
        };
        assert_eq!(checked_row_stride(&lengths, &ok)?, 256);

        let oob = FileRows {
            file: 0,
            offset: 3500,
            shape: vec![4, 16, 16],
            dtype: MlxDType::U8,
        };
        assert!(checked_row_stride(&lengths, &oob).is_err());

        let bad_file = FileRows {
            file: 1,
            offset: 0,
            shape: vec![1, 16, 16],
            dtype: MlxDType::U8,
        };
        assert!(checked_row_stride(&lengths, &bad_file).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires an Apple Metal device and MLX 0.32.4 runtime"]
    fn direct_files_fill_unaligned_slots_and_match_bytes() -> Result<()> {
        let stream = Stream::metal(0)?;
        let ws = recommended_working_set_size()?;
        assert!(ws > 0);

        let tmp = std::env::temp_dir().join(format!(
            "apxinf-direct-slot-test-{}.bin",
            std::process::id()
        ));
        // Deliberately unaligned header (777 bytes) + 6 rows of 512 bytes each.
        let mut data = vec![0xAAu8; 777];
        for row in 0..6u8 {
            for b in 0..512usize {
                data.push(row.wrapping_mul(37).wrapping_add((b & 0xFF) as u8));
            }
        }
        std::fs::write(&tmp, &data)?;

        let files = DirectFiles::open(&stream, std::slice::from_ref(&tmp))?;
        let tensor = FileRows {
            file: 0,
            offset: 777,
            shape: vec![6, 512],
            dtype: MlxDType::U8,
        };
        let pool = SlotArray::alloc(&stream, 4, &[512], MlxDType::U8)?;
        files.fill_slots(
            &[
                SlotWrite {
                    tensor: &tensor,
                    source_row: 5,
                    target: &pool,
                    target_slot: 2,
                },
                SlotWrite {
                    tensor: &tensor,
                    source_row: 1,
                    target: &pool,
                    target_slot: 0,
                },
            ],
            2,
        )?;
        // Reject duplicate slot destination.
        assert!(files
            .fill_slots(
                &[
                    SlotWrite {
                        tensor: &tensor,
                        source_row: 0,
                        target: &pool,
                        target_slot: 1,
                    },
                    SlotWrite {
                        tensor: &tensor,
                        source_row: 2,
                        target: &pool,
                        target_slot: 1,
                    },
                ],
                2,
            )
            .is_err());

        let idx = Array::from_u32(&stream, &[2], &[2, 0])?;
        let gathered = pool.array().take(&idx, 0)?;
        let out = gathered.to_bytes()?;
        assert_eq!(&out[..512], &data[777 + 5 * 512..777 + 6 * 512]);
        assert_eq!(&out[512..], &data[777 + 512..777 + 2 * 512]);

        let _ = std::fs::remove_file(&tmp);
        Ok(())
    }
}
