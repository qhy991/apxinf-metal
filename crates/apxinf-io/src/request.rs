//! The request primitives. `Extent` is the single load shape both the CPU path
//! and page expansion use; validation lives here as pure arithmetic.

/// A byte range of the source file into a byte range of the slot buffer.
/// `loadBuffer` is byte-granular, so no alignment field exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    pub file_offset: u64,
    pub dst_offset: u64,
    pub len: u64,
}

impl Extent {
    pub fn new(file_offset: u64, dst_offset: u64, len: u64) -> Self {
        Extent { file_offset, dst_offset, len }
    }
}

/// Linear page mapping for device-produced lists: page id `p` becomes
/// `Extent { file_offset: base_offset + p * page_bytes, dst_offset: p * page_bytes,
/// len: page_bytes }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTable {
    pub base_offset: u64,
    pub page_bytes: u64,
}

/// Configuration for one device-produced request channel. One per engine in v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSourceConfig {
    /// Page ids per selection round. The engine bounds its index buffer at
    /// `index_capacity * 8 + 8` bytes per slot and requires
    /// `index_capacity * page_table.page_bytes <= geometry.slot_bytes`.
    pub index_capacity: u32,
    pub page_table: PageTable,
}

/// Reject an extent that falls outside the file or the slot, matching the
/// native boundary so the ring is untouched on a bad request.
pub(crate) fn validate_extents(
    extents: &[Extent],
    file_len: u64,
    slot_bytes: u64,
    max_loads: u32,
) -> Result<(), String> {
    if extents.len() > max_loads as usize {
        return Err("batch larger than max_loads_per_batch".to_string());
    }
    for e in extents {
        if e.len == 0 {
            return Err("zero-length extent".to_string());
        }
        if e.file_offset > file_len || e.len > file_len - e.file_offset {
            return Err("file extent past end of file".to_string());
        }
        if e.dst_offset > slot_bytes || e.len > slot_bytes - e.dst_offset {
            return Err("destination span exceeds the slot".to_string());
        }
    }
    for i in 0..extents.len() {
        for j in (i + 1)..extents.len() {
            let a = &extents[i];
            let b = &extents[j];
            if a.dst_offset < b.dst_offset + b.len && b.dst_offset < a.dst_offset + a.len {
                return Err("overlapping destination ranges".to_string());
            }
        }
    }
    Ok(())
}
