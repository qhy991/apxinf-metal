//! Bounded, per-layer residency scheduler for streamed MoE expert slots.
//!
//! Implements the dual-timescale decayed LFU+LRU eviction policy, `ensure_split`
//! hit/miss overlap scheduler, and entropy-proportional per-layer capacity
//! allocator matching `apxinf-storage::experts`. Resident hit slots and victim
//! miss slots are strictly disjoint so GPU compute on hits overlaps storage
//! reads into victim slots.

use apxinf_core::{Error, Result};

/// Execution phase controlling usage weight decay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Phase {
    Prefill,
    Decode,
}

/// One missing expert, its exclusive destination slot, and the previously
/// resident expert evicted from that slot (if any) for L2 victim demotion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Fill {
    pub expert: usize,
    pub slot: usize,
    pub evicted: Option<usize>,
}

/// One route position paired with its assigned resident slot and expert ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RouteSlot {
    pub index: usize,
    pub expert: usize,
    pub slot: usize,
}

/// Hit/miss split returned by [`ExpertSlots::ensure_split`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitSlots {
    pub hits: Vec<RouteSlot>,
    pub misses: Vec<RouteSlot>,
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
    // Dual-timescale decay: short burst half-life 16 steps + long sustained
    // half-life 128 steps retained across eviction.
    fn decayed(&self, step: u64) -> (f64, f64) {
        let age = (step - self.last) as f64;
        (
            self.recent * (-age / 16.0).exp2(),
            self.sustained * (-age / 128.0).exp2(),
        )
    }

    fn score(&self, step: u64) -> f64 {
        let (recent, sustained) = self.decayed(step);
        recent + sustained * 0.5
    }
}

/// Per-layer resident expert slot tracker.
pub(super) struct ExpertSlots {
    usage: Vec<Usage>,
    resident: Vec<usize>,
    /// Free slots paired with the evicted expert that previously occupied them
    /// (for exclusive L2 demotion prior to overwrite).
    free: Vec<(usize, Option<usize>)>,
    step: u64,
    prefill_dampen_above: usize,
    batch_limit: usize,
    /// W-TinyLFU probation admission: first-time cold decode misses receive a
    /// lower initial score while recording ghost history, preventing 1-hit
    /// wonders from evicting proven multi-hit experts.
    probation_admission: bool,
}

impl ExpertSlots {
    pub(super) fn new(
        experts: usize,
        capacity: usize,
        prefill_dampen_above: usize,
        batch_limit: usize,
    ) -> Result<Self> {
        if capacity == 0 || capacity > experts || batch_limit == 0 {
            return Err(Error::Contract("invalid expert cache geometry"));
        }
        let probation_admission = std::env::var("APXINF_INKLING2_SLOT_POLICY")
            .ok()
            .map(|v| !matches!(v.trim(), "legacy" | "0" | "off"))
            .unwrap_or(true);
        Ok(Self {
            usage: (0..experts).map(|_| Usage::default()).collect(),
            resident: Vec::with_capacity(capacity),
            free: (0..capacity).map(|s| (s, None)).collect(),
            step: 0,
            prefill_dampen_above,
            batch_limit,
            probation_admission,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.free.len() + self.resident.len()
    }

    pub(super) fn free_len(&self) -> usize {
        self.free.len()
    }

    pub(super) fn is_resident(&self, expert: usize) -> bool {
        self.usage.get(expert).is_some_and(|u| u.slot.is_some())
    }

    pub(super) fn slot_of(&self, expert: usize) -> Option<usize> {
        self.usage.get(expert).and_then(|u| u.slot)
    }

    /// True if `expert` has proven recent/ghost history (`sustained >= 0.45`)
    /// justifying L1 admission instead of a zero-pollution scratch bypass.
    pub(super) fn has_ghost_history(&self, expert: usize) -> bool {
        self.usage
            .get(expert)
            .is_some_and(|u| u.decayed(self.step).1 >= 0.45)
    }

    /// Record a first-time cold miss that bypassed L1 via the shared scratch
    /// pool. Updates ghost history (`sustained += 0.50`) without evicting any
    /// L1 slot so a prompt second occurrence promotes immediately into L1.
    pub(super) fn record_ghost_miss(&mut self, expert: usize) {
        if let Some(usage) = self.usage.get_mut(expert) {
            let (recent, sustained) = usage.decayed(self.step);
            usage.recent = recent + 0.10;
            usage.sustained = sustained + 0.50;
            usage.last = self.step;
        }
    }

    /// Demote newly admitted L1 experts that were only requested by rejected
    /// speculative draft tokens so they are evicted first on the next miss.
    pub(super) fn demote_rejected(&mut self, experts: &[usize]) {
        for &id in experts {
            if let Some(usage) = self.usage.get_mut(id) {
                if usage.slot.is_some() {
                    usage.recent = 0.0;
                    usage.sustained = 0.0;
                }
            }
        }
    }

    /// Record dampened prefill usage for an overflow expert seeded directly into L2.
    pub(super) fn record_prefill_l2(&mut self, expert: usize, count: u32) {
        if let Some(usage) = self.usage.get_mut(expert) {
            let (recent, sustained) = usage.decayed(self.step);
            let w = (count as f64) * 0.125;
            usage.recent = recent + w;
            usage.sustained = sustained + w;
            usage.last = self.step;
        }
    }

    pub(super) fn ensure(
        &mut self,
        ids: &[usize],
        phase: Phase,
        fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<Vec<usize>> {
        Ok(self.ensure_split(ids, phase, |_| Ok(()), fill)?.slots)
    }

    /// Split `ids` into resident hits and missing fills so device compute on
    /// `hits` overlaps storage reads into strictly disjoint victim slots.
    ///
    /// `on_hits` is invoked after hits are pinned and victims are chosen, and
    /// strictly *before* any `fill` chunk runs. Every slot in `hits` is
    /// guaranteed to be disjoint from every `Fill::slot` passed to `fill`.
    /// A failed `fill` leaves all attempted destinations unpublished while
    /// preserving hits for retry.
    pub(super) fn ensure_split(
        &mut self,
        ids: &[usize],
        phase: Phase,
        on_hits: impl FnOnce(&[RouteSlot]) -> Result<()>,
        fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<SplitSlots> {
        self.ensure_split_weighted(ids, phase, 1, |_| 1.0, on_hits, fill)
    }

    /// Weighted variant of [`Self::ensure_split`] for multi-token verify
    /// batches: advances the decay clock by `step_inc` tokens and weights each
    /// expert's recency/sustained increment by `weight_of(expert)` (e.g., its
    /// occurrence count across tokens in the verify batch) so experts shared
    /// across multiple tokens stay pinned while 1-hit cold misses stay in
    /// probation.
    pub(super) fn ensure_split_weighted(
        &mut self,
        ids: &[usize],
        phase: Phase,
        step_inc: u64,
        weight_of: impl Fn(usize) -> f64,
        on_hits: impl FnOnce(&[RouteSlot]) -> Result<()>,
        mut fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<SplitSlots> {
        let capacity = self.capacity();
        let mut needed = Vec::with_capacity(ids.len().min(capacity));
        for &id in ids {
            if id >= self.usage.len() {
                return Err(Error::Contract("unknown expert id"));
            }
            if !needed.contains(&id) {
                if needed.len() == capacity {
                    return Err(Error::Contract("route exceeds expert slot capacity"));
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

        self.step += step_inc.max(1);
        let base_weight = if phase == Phase::Prefill && needed.len() > self.prefill_dampen_above {
            0.125
        } else {
            1.0
        };
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for id in needed {
            let usage = &mut self.usage[id];
            let (recent, sustained) = usage.decayed(self.step);
            let is_resident = usage.slot.is_some();
            let w = base_weight * weight_of(id).max(0.1);
            if self.probation_admission
                && !is_resident
                && phase == Phase::Decode
                && sustained < 0.45
                && w <= 1.0
            {
                // First-time cold 1-hit miss: enter probation so 1-hit wonders
                // are evicted before proven warm experts, while recording ghost
                // history (`sustained += 0.50`) so a prompt 2nd hit promotes
                // immediately to full residency.
                usage.recent = recent + 0.10;
                usage.sustained = sustained + 0.50;
            } else {
                usage.recent = recent + w;
                usage.sustained = sustained + w;
            }
            usage.last = self.step;
            if is_resident {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }

        // Remove hits from the victim pool before picking any victim so hits
        // remain resident and disjoint from every fill destination.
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
                .map(|&(id, _)| (self.usage[id].slot.take().unwrap(), Some(id)));
            self.free.splice(..0, victims);
            self.resident.retain(|&id| self.usage[id].slot.is_some());
        }
        self.resident.extend(hits);

        let mut hit_routes = Vec::with_capacity(ids.len());
        let mut miss_positions = Vec::new();
        for (index, &id) in ids.iter().enumerate() {
            if let Some(slot) = self.usage[id].slot {
                hit_routes.push(RouteSlot {
                    index,
                    expert: id,
                    slot,
                });
            } else {
                miss_positions.push((index, id));
            }
        }
        if !hit_routes.is_empty() {
            on_hits(&hit_routes)?;
        }

        // Leave destinations on the free list until every fill chunk succeeds.
        // Clear any evicted tag on failure so a subsequent retry never demotes
        // partially overwritten bytes.
        let writes: Vec<_> = misses
            .into_iter()
            .zip(self.free.iter().rev())
            .map(|(expert, &(slot, evicted))| Fill {
                expert,
                slot,
                evicted,
            })
            .collect();
        let start = self.free.len() - writes.len();
        for chunk in writes.chunks(self.batch_limit) {
            if let Err(err) = fill(chunk) {
                for (_, ev) in &mut self.free[start..] {
                    *ev = None;
                }
                return Err(err);
            }
        }
        self.free.truncate(start);
        for Fill { expert, slot, .. } in writes {
            self.usage[expert].slot = Some(slot);
            self.resident.push(expert);
        }

        let miss_routes = miss_positions
            .into_iter()
            .map(|(index, id)| RouteSlot {
                index,
                expert: id,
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
pub(super) fn allocate_layer_capacities(
    weights: &[f64],
    total_slots: usize,
    min_slots: usize,
    max_slots: usize,
) -> Result<Vec<usize>> {
    if weights.is_empty()
        || min_slots > max_slots
        || total_slots < weights.len().saturating_mul(min_slots)
        || total_slots > weights.len().saturating_mul(max_slots)
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(Error::Contract(
            "invalid per-layer slot allocation parameters",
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
            .ok_or(Error::Contract("cannot shrink slot budget"))?;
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
            .ok_or(Error::Contract("cannot grow slot budget"))?;
        caps[idx] += 1;
        sum += 1;
    }
    Ok(caps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashSet;

    #[test]
    fn ensure_split_runs_on_hits_before_disjoint_fills() -> Result<()> {
        let mut cache = ExpertSlots::new(16, 4, 8, 8)?;
        let initial = cache.ensure(&[0, 1, 2, 3], Phase::Decode, |_| Ok(()))?;
        assert_eq!(initial.len(), 4);

        let order = RefCell::new(Vec::new());
        let mut hit_slot_set = HashSet::new();
        let mut fill_slot_set = HashSet::new();
        let mut evicted_experts = Vec::new();

        let split = cache.ensure_split(
            &[1, 5, 3, 7],
            Phase::Decode,
            |hits| {
                order.borrow_mut().push("hits");
                for h in hits {
                    hit_slot_set.insert(h.slot);
                }
                Ok(())
            },
            |fills| {
                order.borrow_mut().push("fill");
                for f in fills {
                    fill_slot_set.insert(f.slot);
                    evicted_experts.push(f.evicted);
                }
                Ok(())
            },
        )?;

        assert_eq!(*order.borrow(), vec!["hits", "fill"]);
        assert_eq!(split.hits.len(), 2);
        assert_eq!(split.misses.len(), 2);
        assert!(hit_slot_set.is_disjoint(&fill_slot_set));
        assert!(evicted_experts
            .iter()
            .all(|e| matches!(e, Some(0) | Some(2))));
        for h in &split.hits {
            assert_eq!(split.slots[h.index], h.slot);
        }
        for m in &split.misses {
            assert_eq!(split.slots[m.index], m.slot);
        }
        Ok(())
    }

    #[test]
    fn failed_fill_preserves_hits_and_leaves_misses_unpublished() -> Result<()> {
        let mut cache = ExpertSlots::new(8, 3, 8, 8)?;
        let s0 = cache.ensure(&[0, 1, 2], Phase::Decode, |_| Ok(()))?;
        let err = cache.ensure(&[1, 4], Phase::Decode, |_| {
            Err(Error::Other("io fail".into()))
        });
        assert!(err.is_err());
        assert!(cache.is_resident(1));
        assert!(!cache.is_resident(4));

        // Retrying succeeds, keeps expert 1 in its original slot, and clears stale evicted tag.
        let mut reloaded = Vec::new();
        let s1 = cache.ensure(&[1, 4], Phase::Decode, |fills| {
            assert_eq!(fills.len(), 1);
            assert_eq!(fills[0].evicted, None);
            reloaded.push(fills[0].expert);
            Ok(())
        })?;
        assert_eq!(reloaded, vec![4]);
        assert_eq!(s1[0], s0[1]);
        Ok(())
    }

    #[test]
    fn allocate_layer_capacities_preserves_sum_and_bounds() -> Result<()> {
        let weights = [2.0, 1.5, 1.0, 0.5, 0.25];
        let caps = allocate_layer_capacities(&weights, 100, 8, 40)?;
        assert_eq!(caps.iter().sum::<usize>(), 100);
        assert!(caps.iter().all(|&c| (8..=40).contains(&c)));
        assert!(caps[0] > caps[4]);
        Ok(())
    }
}
