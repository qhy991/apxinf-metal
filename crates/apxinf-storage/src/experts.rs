//! Bounded, per-layer residency for streamed mixture-of-experts weights.
//!
//! The caller owns the slot buffers and the execution stream. This module only
//! maps already selected expert IDs to slots and loads their bytes on misses.

use crate::{StorageBackend, StorageError};
use rayon::prelude::*;

/// A wide verification step is still decode, even when it touches many experts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// One previously absent expert and its exclusive destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fill {
    pub expert: usize,
    pub slot: usize,
}

/// One route position paired with its assigned resident slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteSlot {
    pub index: usize,
    pub slot: usize,
}

/// Hit/miss split returned by [`ExpertSlots::ensure_split`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SplitSlots {
    /// Route positions whose experts were already resident before fills ran.
    pub hits: Vec<RouteSlot>,
    /// Route positions whose experts were loaded into disjoint victim slots.
    pub misses: Vec<RouteSlot>,
    /// Full route-ordered slot mapping matching the input `ids`.
    pub slots: Vec<usize>,
}

#[derive(Default)]
struct Usage {
    recent: f64,
    sustained: f64,
    last: u64,
    slot: Option<usize>,
}

impl Usage {
    // Keep both histories across eviction. A short burst should decay faster
    // than the evidence of repeated reuse over many verification steps.
    fn decayed(&self, step: u64) -> (f64, f64) {
        let age = (step - self.last) as f64;
        (
            self.recent * (-age / 8.0).exp2(),
            self.sustained * (-age / 64.0).exp2(),
        )
    }

    fn score(&self, step: u64) -> f64 {
        let (recent, sustained) = self.decayed(step);
        recent + sustained * 0.18
    }
}

/// An opt-in cache for one immutable set of expert weights in one layer.
/// Recreate it if the backing weights or slot buffers change.
pub struct ExpertSlots {
    usage: Vec<Usage>,
    // Oldest first, to break ties in the decayed scores.
    resident: Vec<usize>,
    free: Vec<usize>,
    step: u64,
    batch_limit: usize,
}

impl ExpertSlots {
    /// Bound resident experts by capacity and each fill by the number of misses.
    pub fn new(experts: usize, capacity: usize, batch_limit: usize) -> Result<Self, StorageError> {
        if capacity == 0 || capacity > experts || batch_limit == 0 {
            return Err(StorageError::InvalidAlignment(
                "invalid expert cache geometry".into(),
            ));
        }
        Ok(Self {
            usage: (0..experts).map(|_| Usage::default()).collect(),
            resident: Vec::with_capacity(capacity),
            free: (0..capacity).collect(),
            step: 0,
            batch_limit,
        })
    }

    /// Return one slot per input ID, preserving order and repeats. Slots are
    /// valid until the next call. The fill callback must drain previous device
    /// consumers before writing and finish all writes and checks before returning.
    /// A failed fill invalidates every destination of this request, even if an
    /// earlier chunk succeeded. Existing hits remain usable on retry.
    pub fn ensure(
        &mut self,
        ids: &[usize],
        phase: Phase,
        fill: impl FnMut(&[Fill]) -> Result<(), StorageError>,
    ) -> Result<Vec<usize>, StorageError> {
        Ok(self.ensure_split(ids, phase, |_| {}, fill)?.slots)
    }

    /// Split a route into already-resident hits and missing fills so device
    /// compute on `hits` can overlap with storage reads into strictly disjoint
    /// victim slots.
    ///
    /// `on_hits` is invoked after hits are pinned and victims are chosen, and
    /// strictly *before* any `fill` chunk runs. Every slot in `hits` is
    /// guaranteed to be disjoint from every `Fill::slot` written by `fill`.
    /// A failed fill leaves all attempted destinations unpublished while
    /// preserving hits for retry.
    pub fn ensure_split(
        &mut self,
        ids: &[usize],
        phase: Phase,
        on_hits: impl FnOnce(&[RouteSlot]),
        mut fill: impl FnMut(&[Fill]) -> Result<(), StorageError>,
    ) -> Result<SplitSlots, StorageError> {
        let capacity = self.free.len() + self.resident.len();
        let mut needed = Vec::with_capacity(ids.len().min(capacity));
        for &id in ids {
            if id >= self.usage.len() {
                return Err(StorageError::InvalidAlignment(format!(
                    "unknown expert {id}"
                )));
            }
            if !needed.contains(&id) {
                if needed.len() == capacity {
                    return Err(StorageError::OutOfMemory);
                }
                needed.push(id);
            }
        }
        if needed.is_empty() {
            return Ok(SplitSlots {
                hits: Vec::new(),
                misses: Vec::new(),
                slots: Vec::new(),
            });
        }

        self.step += 1;
        let weight = if phase == Phase::Prefill && needed.len() > self.batch_limit {
            0.125
        } else {
            1.0
        };
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for id in needed {
            let usage = &mut self.usage[id];
            let (recent, sustained) = usage.decayed(self.step);
            usage.recent = recent + weight;
            usage.sustained = sustained + weight;
            usage.last = self.step;
            if usage.slot.is_some() {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }

        // Remove hits from the victim pool before selecting even the first
        // victim. A hit at the end of the route must survive earlier misses.
        self.resident.retain(|&id| self.usage[id].last != self.step);
        let evict = misses.len().saturating_sub(self.free.len());
        if evict > 0 {
            let mut candidates: Vec<_> = self
                .resident
                .iter()
                .map(|&id| (id, self.usage[id].score(self.step)))
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            let victims = candidates[..evict]
                .iter()
                .rev()
                .map(|&(id, _)| self.usage[id].slot.take().unwrap());
            self.free.splice(..0, victims);
            self.resident.retain(|&id| self.usage[id].slot.is_some());
        }
        self.resident.extend(hits);

        // Build hit route positions before launching fills so the caller can
        // dispatch device work on resident experts while storage reads misses.
        let mut hit_routes = Vec::with_capacity(ids.len());
        let mut miss_positions = Vec::new();
        for (index, &id) in ids.iter().enumerate() {
            if let Some(slot) = self.usage[id].slot {
                hit_routes.push(RouteSlot { index, slot });
            } else {
                miss_positions.push((index, id));
            }
        }
        if !hit_routes.is_empty() {
            on_hits(&hit_routes);
        }

        // Leave destinations on the free list until the entire fill commits.
        let writes: Vec<_> = misses
            .into_iter()
            .zip(self.free.iter().rev())
            .map(|(expert, &slot)| Fill { expert, slot })
            .collect();
        for chunk in writes.chunks(self.batch_limit) {
            fill(chunk)?;
        }
        self.free.truncate(self.free.len() - writes.len());
        for Fill { expert, slot } in writes {
            self.usage[expert].slot = Some(slot);
            self.resident.push(expert);
        }

        let miss_routes = miss_positions
            .into_iter()
            .map(|(index, id)| RouteSlot {
                index,
                slot: self.usage[id].slot.unwrap(),
            })
            .collect();
        let slots = ids.iter().map(|&id| self.usage[id].slot.unwrap()).collect();
        Ok(SplitSlots {
            hits: hit_routes,
            misses: miss_routes,
            slots,
        })
    }
}

/// Allocate a fixed total slot budget across layers proportionally to
/// independent per-layer routing entropy `weights`, clamped to `[min_slots, max_slots]`.
pub fn allocate_layer_capacities(
    weights: &[f64],
    total_slots: usize,
    min_slots: usize,
    max_slots: usize,
) -> Result<Vec<usize>, StorageError> {
    if weights.is_empty()
        || min_slots == 0
        || min_slots > max_slots
        || total_slots < weights.len().saturating_mul(min_slots)
        || total_slots > weights.len().saturating_mul(max_slots)
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(StorageError::InvalidAlignment(
            "invalid per-layer slot allocation parameters".into(),
        ));
    }

    let weight_sum: f64 = weights.iter().sum();
    let mut caps: Vec<usize> = weights
        .iter()
        .map(|&w| {
            let scaled = (total_slots as f64 * (w / weight_sum)).round() as usize;
            scaled.clamp(min_slots, max_slots)
        })
        .collect();

    let mut sum: usize = caps.iter().sum();
    while sum > total_slots {
        let idx = (0..caps.len())
            .filter(|&i| caps[i] > min_slots)
            .max_by(|&a, &b| caps[a].cmp(&caps[b]).then_with(|| b.cmp(&a)))
            .ok_or_else(|| StorageError::InvalidAlignment("cannot shrink slot budget".into()))?;
        caps[idx] -= 1;
        sum -= 1;
    }
    while sum < total_slots {
        let idx = (0..caps.len())
            .filter(|&i| caps[i] < max_slots)
            .max_by(|&a, &b| {
                let pa = weights[a] / (caps[a] + 1) as f64;
                let pb = weights[b] / (caps[b] + 1) as f64;
                pa.total_cmp(&pb).then_with(|| b.cmp(&a))
            })
            .ok_or_else(|| StorageError::InvalidAlignment("cannot grow slot budget".into()))?;
        caps[idx] += 1;
        sum += 1;
    }
    Ok(caps)
}

/// One weight or scale slice from the caller's checked checkpoint index.
/// The destination length is the exact size of the slice.
pub struct ExpertSlice<'a> {
    pub source: &'a dyn StorageBackend,
    pub offset: u64,
    pub crc32: u32,
    pub destination: &'a mut [u8],
}

fn read_slices_inner(
    slices: &mut [ExpertSlice<'_>],
    verify_crc: bool,
) -> Result<(), StorageError> {
    for slice in slices.iter() {
        let end = slice.offset.checked_add(slice.destination.len() as u64);
        if slice.destination.is_empty() || !matches!(end, Some(n) if n <= slice.source.file_len()) {
            return Err(StorageError::InvalidAlignment(
                "invalid expert slice".into(),
            ));
        }
    }
    slices.par_iter_mut().try_for_each(|slice| {
        let n = slice.source.read(slice.offset, slice.destination)?;
        if n != slice.destination.len() {
            return Err(StorageError::IoError(format!(
                "short read at expert offset {}",
                slice.offset
            )));
        }
        if verify_crc && crc32fast::hash(slice.destination) != slice.crc32 {
            return Err(StorageError::IoError(format!(
                "CRC mismatch at expert offset {}",
                slice.offset
            )));
        }
        Ok(())
    })
}

/// Read disjoint slices into slot buffers in parallel. The caller must discard
/// all destinations on error. CRC checks cover each complete, unpadded slice.
pub fn read_checked(slices: &mut [ExpertSlice<'_>]) -> Result<(), StorageError> {
    read_slices_inner(slices, true)
}

/// Read disjoint slices into slot buffers in parallel without per-read CRC32
/// hashing. Intended for immutable, offline-verified local packs where
/// hot-path software hashing is redundant. Bounds checks remain enforced.
pub fn read_unchecked(slices: &mut [ExpertSlice<'_>]) -> Result<(), StorageError> {
    read_slices_inner(slices, false)
}
