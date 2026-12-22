//! Cached, direct-I/O streamed MoE weights for Inkling-2-Small (`oq4e-stream`).
//!
//! Architecture:
//! 1. **Direct 4 KiB-aligned `F_NOCACHE` I/O** ([`DirectFiles`]) for both the
//!    resident dense load and streamed expert fills, preventing macOS page-cache
//!    double-buffering and swap pressure.
//! 2. **Two-tier exclusive resident expert cache** per layer:
//!    - **L1 (`SlotArray` in Metal unified memory)**: preallocated per-layer
//!      buffers directly indexed by `gather_qmm` with zero copy and zero per-step
//!      allocation, managed by dual-timescale decayed LFU+LRU ([`ExpertSlots`]).
//!    - **L2 (`L2VictimCache` in host RAM)**: strictly exclusive secondary cache
//!      holding evicted L1 victims in reusable host buffers outside Metal's
//!      working-set limit; L2 hits swap into L1 in unified RAM (~0.08 ms) with
//!      zero disk reads.
//! 3. **Entropy-allocated per-layer capacities** ([`allocate_layer_capacities`]):
//!    distributes the L1 and L2 slot budgets proportionally to Inkling-2-Small's
//!    48-layer routing perplexity profile (`w^0.60`), giving broad early layers
//!    more slots and narrow late layers fewer slots.
//! 4. **Hit/miss GPU+I/O overlap** ([`ExpertSlots::ensure_split`]): dispatches
//!    Metal compute on resident L1 hits via `stream.async_eval` before reading
//!    disk misses into strictly disjoint victim slots.

mod checkpoint;
mod l3_nvme;
mod slots;

use super::{config::QuantSpec, weights::ExpertProjWeight, Config};
use apxinf_core::{Error, Result};
use apxinf_mlx::{
    physical_memory_size, recommended_working_set_size, Array, DirectFiles, FileRows, SlotArray,
    SlotWrite, Stream,
};
pub(super) use checkpoint::validate_config;
use checkpoint::{Layer, Layout};
use l3_nvme::{checkpoint_fingerprint, load_or_cache_resident, L3NvmeCache};
use slots::{allocate_layer_capacities, ExpertSlots, Fill, Phase, RouteSlot};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::Path,
    rc::Rc,
    time::Instant,
};

const EXPERTS: usize = 384;
const TOP_K: usize = 8;
const NUM_LAYERS: usize = 48;
const DEFAULT_IO_LANES: usize = 4;
/// Higher default direct-I/O concurrency when backed by local NVMe L3 (`~13 GB/s`),
/// saturating multi-expert verify batches while keeping external USB at 4 lanes.
const L3_DEFAULT_IO_LANES: usize = 12;
const DEFAULT_L3_NVME_CACHE_GB: usize = 128;
/// Safety headroom reserved below Metal's `recommendedMaxWorkingSetSize` when
/// L2 host-RAM cache is also active (pure external SSD mode).
const DEFAULT_L1_HEADROOM_BYTES: usize = 14_500 * 1024 * 1024;
/// Tighter L1 headroom when L3 NVMe replaces L2 host RAM (`L2 = 0`), allowing
/// ~82 L1 slots/layer (~74.0 GiB MLX peak, safely below the ~75.5 GiB cliff).
const L3_L1_HEADROOM_BYTES: usize = 5_200 * 1024 * 1024;
/// Additional Metal working-set headroom reserved when the Q8 DSpark MTP
/// drafter (`mtp.safetensors` / `draft_q8.l3`, ~1.8 GiB) is loaded, trimming
/// auto L1 from ~82 to ~80 slots/layer (~74.2 GiB MLX peak, zero swap).
const DRAFT_L1_HEADROOM_BYTES: usize = 1_600 * 1024 * 1024;
/// Minimum experts kept per decode layer when opt-in `APXINF_INKLING2_MISS_PRUNE`
/// skips low-weight cold misses.
const MISS_PRUNE_MIN_KEEP: usize = 4;
/// Minimum fraction of original routing weight mass preserved when pruning misses.
const MISS_PRUNE_MIN_WEIGHT_FRAC: f32 = 0.65;
/// Safety headroom reserved below physical RAM (`84%` cap minus this margin)
/// when sizing the optional exclusive host-RAM L2 victim cache.
const DEFAULT_L2_OS_MARGIN_BYTES: usize = 2_500 * 1024 * 1024;

/// Out-of-sample calibrated per-layer routing perplexity weights (mean = 1.0)
/// for Inkling-2-Small's 48 layers (Pearson r = 0.90–0.96 across independent
/// prompts). Raised to `0.60` to balance broad early layers against narrow late
/// layers without starving low-entropy layers during prefill.
const LAYER_PERPLEXITY_PRIOR: [f64; NUM_LAYERS] = [
    1.590, 1.694, 2.138, 2.171, 2.093, 1.952, 1.522, 1.080, 0.780, 0.723, 0.915, 1.004, 0.348,
    1.019, 0.958, 0.877, 1.067, 1.276, 1.399, 0.925, 0.732, 0.720, 0.817, 1.105, 0.749, 0.824,
    0.577, 0.636, 1.169, 1.159, 0.721, 0.853, 0.739, 0.854, 1.187, 1.255, 0.384, 0.865, 0.692,
    0.645, 0.600, 0.888, 0.274, 0.537, 0.912, 0.806, 0.903, 0.865,
];
const ENTROPY_EXPONENT: f64 = 0.60;

/// Checkpoint byte counts, excluding vision and draft tensors. These are
/// payload sizes, independent of allocator overhead or operating system caches.
#[derive(Debug, PartialEq, Eq)]
pub struct StreamingInfo {
    pub shards: usize,
    pub resident_bytes: usize,
    pub expert_bytes: usize,
}

/// Result summary of packing an entire Inkling-2-Small checkpoint into a 4 KiB-aligned
/// local NVMe L3 store (`resident.l3` + `experts.l3`).
#[derive(Debug, PartialEq, Eq)]
pub struct L3PackSummary {
    pub resident_bytes: usize,
    pub populated_experts: usize,
    pub total_experts: usize,
}

/// Validate the configuration and shard headers without creating an MLX stream
/// or reading tensor payloads. This does not test Metal I/O or model execution.
pub fn inspect_streaming(dir: &Path) -> Result<StreamingInfo> {
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    Ok(Layout::scan(dir, &config)?.info)
}

/// Pack 100% of a checkpoint's resident dense tensors (`resident.l3`) and all
/// routed experts (`experts.l3` + `index.bin`) into `cache_dir` using 4 KiB-aligned
/// `F_NOCACHE` I/O so subsequent runs operate entirely on local NVMe with zero
/// external-SSD reads. Resumable across layers.
pub fn pack_l3_nvme(dir: &Path, cache_dir: &Path, cache_gb: usize) -> Result<L3PackSummary> {
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let layout = Layout::scan(dir, &config)?;
    let nvme_cache_dir = std::env::var("APXINF_INKLING2_NVME_CACHE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let io_lanes = resolve_io_lanes_with_default(if nvme_cache_dir.is_some() {
        L3_DEFAULT_IO_LANES
    } else {
        DEFAULT_IO_LANES
    })?;
    let stream = Stream::metal(0)?;
    let files = DirectFiles::open_with_cache(&stream, &layout.paths, true)?;
    let expert_bytes_per_layer = layout
        .layers
        .first()
        .map(|l| l.fields.iter().map(field_row_bytes).sum::<usize>())
        .unwrap_or(0);
    let fp = checkpoint_fingerprint(
        &layout.paths,
        layout.info.resident_bytes,
        layout.info.expert_bytes,
        expert_bytes_per_layer,
    )?;
    // Pack resident dense tensors first (`resident.l3` + `resident.idx`), then drop
    // the MLX arrays immediately so packing experts stays under ~1.5 GiB RAM.
    let fixed = load_or_cache_resident(&stream, cache_dir, fp, &layout.resident, &files, io_lanes)?;
    drop(fixed);
    let (populated_experts, total_experts) = L3NvmeCache::pack_all_from_source(
        cache_dir,
        cache_gb,
        expert_bytes_per_layer,
        fp,
        &layout.layers,
        EXPERTS,
        &files,
        io_lanes,
    )?;
    Ok(L3PackSummary {
        resident_bytes: layout.info.resident_bytes,
        populated_experts,
        total_experts,
    })
}

struct StreamStatsInner {
    l1_total_slots: usize,
    l2_total_slots: usize,
    io_lanes: usize,
    l1_pool_bytes: usize,
    l2_max_bytes: usize,
    decode_l1_hits: Cell<u64>,
    decode_l2_hits: Cell<u64>,
    decode_disk_misses: Cell<u64>,
    decode_scratch_bypasses: Cell<u64>,
    decode_pruned_misses: Cell<u64>,
    decode_overlaps: Cell<u64>,
    prefill_fills: Cell<u64>,
    prefill_overflow_reads: Cell<u64>,
    io_ns: Cell<u64>,
    route_sync_ns: Cell<u64>,
    gpu_build_ns: Cell<u64>,
    l3: Option<Rc<L3NvmeCache>>,
    report_on_drop: bool,
}

impl Drop for StreamStatsInner {
    fn drop(&mut self) {
        if !self.report_on_drop {
            return;
        }
        let l1 = self.decode_l1_hits.get();
        let l2 = self.decode_l2_hits.get();
        let disk = self.decode_disk_misses.get();
        let total = l1 + l2 + disk;
        let l1_pct = if total > 0 {
            100.0 * l1 as f64 / total as f64
        } else {
            0.0
        };
        let ram_pct = if total > 0 {
            100.0 * (l1 + l2) as f64 / total as f64
        } else {
            0.0
        };
        let mem = apxinf_mlx::memory_stats().ok();
        let l3_summary = if let Some(l3) = &self.l3 {
            let (h, m, w, d) = l3.stats_snapshot();
            format!(
                " l3_nvme={}/{} (hits={}/{} writes={} dropped={})",
                l3.populated_slots(),
                l3.max_slots(),
                h,
                h + m,
                w,
                d
            )
        } else {
            String::new()
        };
        let pruned = self.decode_pruned_misses.get();
        let pruned_str = if pruned > 0 {
            format!(" pruned_misses={pruned}")
        } else {
            String::new()
        };
        let bypasses = self.decode_scratch_bypasses.get();
        let bypass_str = if bypasses > 0 {
            format!(" scratch_bypass={bypasses}")
        } else {
            String::new()
        };
        eprintln!(
            "inkling2-stream stats: l1_slots={} ({:.2} GiB) l2_slots={} ({:.2} GiB) lanes={} decode_ram_hits={}/{} ({:.1}%, l1={:.1}%, l2={}) disk_misses={}{}{} overlaps={} prefill_fills={} prefill_overflow={} io={:.2}s route_sync={:.2}s gpu_build={:.2}s mlx_peak={:.2}GiB{}",
            self.l1_total_slots,
            self.l1_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.l2_total_slots,
            self.l2_max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.io_lanes,
            l1 + l2,
            total,
            ram_pct,
            l1_pct,
            l2,
            disk,
            bypass_str,
            pruned_str,
            self.decode_overlaps.get(),
            self.prefill_fills.get(),
            self.prefill_overflow_reads.get(),
            self.io_ns.get() as f64 / 1e9,
            self.route_sync_ns.get() as f64 / 1e9,
            self.gpu_build_ns.get() as f64 / 1e9,
            mem.map_or(0.0, |m| m.peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            l3_summary,
        );
    }
}

/// Strictly-exclusive host-RAM victim cache for one layer.
/// Stores each evicted expert as one contiguous `Vec<u8>` concatenating all
/// `layer.fields` rows in order. Buffers are pre-allocated and page-touched at
/// construction so hot decode L2 promotions use pure vectorized `memcpy`
/// (~0.2–0.4 ms) with zero OS zero-fill page faults.
struct L2VictimCache {
    capacity: usize,
    expert_bytes: usize,
    tick: u64,
    entries: HashMap<usize, (u64, Vec<u8>)>,
    free_bufs: Vec<Vec<u8>>,
    scratch: Vec<u8>,
}

impl L2VictimCache {
    fn new(capacity: usize, expert_bytes: usize) -> Self {
        let mut free_bufs = Vec::with_capacity(capacity);
        let mut scratch = Vec::new();
        if capacity > 0 && expert_bytes > 0 {
            // Pre-allocate and touch one byte per 16 KiB Apple Silicon page so
            // decode-time L2 demotions never trigger kernel zero-fill faults.
            const PAGE: usize = 16 * 1024;
            for _ in 0..capacity {
                let mut buf = vec![0u8; expert_bytes];
                let mut p = 0usize;
                while p < expert_bytes {
                    buf[p] = 0;
                    p += PAGE;
                }
                free_bufs.push(buf);
            }
            scratch = vec![0u8; expert_bytes];
            let mut p = 0usize;
            while p < expert_bytes {
                scratch[p] = 0;
                p += PAGE;
            }
        }
        Self {
            capacity,
            expert_bytes,
            tick: 0,
            entries: HashMap::with_capacity(capacity),
            free_bufs,
            scratch,
        }
    }

    fn contains(&self, expert: usize) -> bool {
        self.entries.contains_key(&expert)
    }

    fn free_len(&self) -> usize {
        self.capacity.saturating_sub(self.entries.len())
    }

    /// Copy an L2-resident expert into `target_slot` of a temporary `SlotArray`
    /// without removing it from L2 or evicting any L1 slot (used during warm
    /// multi-turn prefill to avoid polluting L1).
    fn copy_into_temp_slot(
        &mut self,
        expert: usize,
        pools: &[SlotArray],
        target_slot: usize,
    ) -> Result<bool> {
        let Some((t, buf)) = self.entries.get_mut(&expert) else {
            return Ok(false);
        };
        self.tick = self.tick.wrapping_add(1);
        *t = self.tick;
        let mut offset = 0usize;
        for pool in pools {
            let stride = pool.row_stride();
            pool.write_slot_from(target_slot, &buf[offset..offset + stride])?;
            offset += stride;
        }
        Ok(true)
    }

    fn take_buffer_for_insert(&mut self) -> Option<Vec<u8>> {
        if self.capacity == 0 {
            return None;
        }
        if let Some(buf) = self.free_bufs.pop() {
            return Some(buf);
        }
        if self.entries.len() < self.capacity {
            return Some(vec![0u8; self.expert_bytes]);
        }
        let oldest = self
            .entries
            .iter()
            .min_by_key(|&(_, &(t, _))| t)
            .map(|(&e, _)| e)?;
        self.entries.remove(&oldest).map(|(_, buf)| buf)
    }

    /// Promote `expert` from L2 into L1 `slot`. If `evicted` was occupying
    /// `slot`, copy the victim out into `self.scratch` and copy the L2 hit in
    /// using contiguous `memcpy` (~0.4 ms vs ~1.4 ms NVMe), then O(1) swap buffers.
    fn promote_into_l1(
        &mut self,
        pools: &[SlotArray],
        expert: usize,
        slot: usize,
        evicted: Option<usize>,
    ) -> Result<bool> {
        let Some((_, mut buf)) = self.entries.remove(&expert) else {
            return Ok(false);
        };
        if let Some(ev) = evicted {
            if self.capacity > 0 && ev != expert {
                if self.scratch.len() != self.expert_bytes {
                    self.scratch.resize(self.expert_bytes, 0);
                }
                let mut offset = 0usize;
                for pool in pools {
                    let stride = pool.row_stride();
                    pool.read_slot_into(slot, &mut self.scratch[offset..offset + stride])?;
                    pool.write_slot_from(slot, &buf[offset..offset + stride])?;
                    offset += stride;
                }
                std::mem::swap(&mut buf, &mut self.scratch);
                self.tick = self.tick.wrapping_add(1);
                self.entries.insert(ev, (self.tick, buf));
                return Ok(true);
            }
        }
        let mut offset = 0usize;
        for pool in pools {
            let stride = pool.row_stride();
            pool.write_slot_from(slot, &buf[offset..offset + stride])?;
            offset += stride;
        }
        if self.entries.len() + self.free_bufs.len() < self.capacity {
            self.free_bufs.push(buf);
        }
        Ok(true)
    }

    /// Demote an expert from `pools[..]` at `slot` into L2.
    fn demote_from_pools(&mut self, pools: &[SlotArray], expert: usize, slot: usize) -> Result<()> {
        if self.capacity == 0 {
            return Ok(());
        }
        if let Some((t, _)) = self.entries.get_mut(&expert) {
            self.tick = self.tick.wrapping_add(1);
            *t = self.tick;
            return Ok(());
        }
        let Some(mut buf) = self.take_buffer_for_insert() else {
            return Ok(());
        };
        let mut offset = 0usize;
        for pool in pools {
            let stride = pool.row_stride();
            pool.read_slot_into(slot, &mut buf[offset..offset + stride])?;
            offset += stride;
        }
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(expert, (self.tick, buf));
        Ok(())
    }
}

struct LayerSlotCache {
    pools: Vec<SlotArray>,
    w13: ExpertProjWeight,
    w2: ExpertProjWeight,
    slots: ExpertSlots,
    l2: L2VictimCache,
}

/// Output of one streamed MoE layer before final token-order combine.
pub(super) struct StreamedMoeOutput {
    pub z: Array,
    pub inv: Option<Array>,
    pub w2_global_scale: Option<Array>,
    /// Optional pruned/renormalized `(inds, weights)` when opt-in
    /// `APXINF_INKLING2_MISS_PRUNE` skips low-weight cold misses.
    pub effective_route: Option<(Array, Array)>,
}

struct LayerScratchView {
    pools: Rc<Vec<SlotArray>>,
    w13: ExpertProjWeight,
    w2: ExpertProjWeight,
    capacity: usize,
}

pub(super) struct StreamedExperts {
    layer_idx: usize,
    files: Rc<DirectFiles>,
    l3: Option<Rc<L3NvmeCache>>,
    io_lanes: usize,
    miss_prune_threshold: f32,
    layer: Layer,
    global: Option<(Array, Array)>,
    cache: Option<RefCell<LayerSlotCache>>,
    scratch: Option<LayerScratchView>,
    /// Newly L1-admitted `(expert_id, min_token_row)` entries from the most
    /// recent multi-token verify pass, used to demote rejected-only experts.
    last_verify_admitted: RefCell<Vec<(usize, usize)>>,
    stats: Rc<StreamStatsInner>,
}

/// Compute safe average per-layer L1 Metal slot capacity from Metal's
/// working-set budget. Returns `0` when the host cannot fit `TOP_K` slots/layer.
fn auto_l1_avg_slots(
    working_set_bytes: usize,
    resident_bytes: usize,
    num_layers: usize,
    expert_bytes_per_layer: usize,
) -> usize {
    auto_l1_avg_slots_with_headroom(
        working_set_bytes,
        resident_bytes,
        num_layers,
        expert_bytes_per_layer,
        DEFAULT_L1_HEADROOM_BYTES,
    )
}

fn auto_l1_avg_slots_with_headroom(
    working_set_bytes: usize,
    resident_bytes: usize,
    num_layers: usize,
    expert_bytes_per_layer: usize,
    headroom_bytes: usize,
) -> usize {
    let slot_cost = match num_layers.checked_mul(expert_bytes_per_layer) {
        Some(v) if v > 0 => v,
        _ => return 0,
    };
    let available = working_set_bytes
        .saturating_sub(resident_bytes)
        .saturating_sub(headroom_bytes);
    let slots = (available / slot_cost).min(EXPERTS);
    if slots < TOP_K {
        0
    } else {
        slots
    }
}

/// Compute safe average per-layer exclusive L2 host-RAM slot capacity from
/// physical unified RAM, strictly outside Metal's working-set pool.
fn auto_l2_avg_slots(
    physical_mem_bytes: usize,
    resident_bytes: usize,
    l1_total_bytes: usize,
    l1_avg_slots: usize,
    num_layers: usize,
    expert_bytes_per_layer: usize,
) -> usize {
    if l1_avg_slots == 0 || l1_avg_slots >= EXPERTS {
        return 0;
    }
    let slot_cost = match num_layers.checked_mul(expert_bytes_per_layer) {
        Some(v) if v > 0 => v,
        _ => return 0,
    };
    let safe_total = (physical_mem_bytes / 100).saturating_mul(84);
    let available = safe_total
        .saturating_sub(resident_bytes)
        .saturating_sub(l1_total_bytes)
        .saturating_sub(DEFAULT_L2_OS_MARGIN_BYTES);
    (available / slot_cost).min(EXPERTS.saturating_sub(l1_avg_slots))
}

fn layer_entropy_weights(num_layers: usize, uniform: bool) -> Vec<f64> {
    if uniform || num_layers != NUM_LAYERS {
        return vec![1.0; num_layers];
    }
    LAYER_PERPLEXITY_PRIOR
        .iter()
        .map(|&w| w.powf(ENTROPY_EXPONENT))
        .collect()
}

fn plan_layer_capacities(
    num_layers: usize,
    avg_l1: usize,
    avg_l2: usize,
    uniform: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if avg_l1 == 0 {
        return Ok((vec![0; num_layers], vec![0; num_layers]));
    }
    let weights = layer_entropy_weights(num_layers, uniform);
    let total_l1 = avg_l1.saturating_mul(num_layers);
    let min_l1 = TOP_K.min(avg_l1);
    let l1_caps = allocate_layer_capacities(&weights, total_l1, min_l1, EXPERTS)?;
    let l2_caps = if avg_l2 == 0 {
        vec![0; num_layers]
    } else {
        let max_total_l2: usize = l1_caps.iter().map(|&c| EXPERTS.saturating_sub(c)).sum();
        let total_l2 = avg_l2.saturating_mul(num_layers).min(max_total_l2);
        if total_l2 == 0 {
            vec![0; num_layers]
        } else {
            // Allocate combined (L1 + L2) with the same entropy prior so total
            // RAM per layer follows the optimal curve, then subtract L1.
            let total_combined = total_l1 + total_l2;
            let combined = allocate_layer_capacities(&weights, total_combined, min_l1, EXPERTS)?;
            let mut l2: Vec<usize> = combined
                .iter()
                .zip(l1_caps.iter())
                .map(|(&tot, &l1)| tot.saturating_sub(l1))
                .collect();
            let mut sum_l2: usize = l2.iter().sum();
            while sum_l2 > total_l2 {
                let Some(idx) = (0..num_layers)
                    .filter(|&i| l2[i] > 0)
                    .max_by_key(|&i| l2[i])
                else {
                    break;
                };
                l2[idx] -= 1;
                sum_l2 -= 1;
            }
            while sum_l2 < total_l2 {
                let Some(idx) = (0..num_layers)
                    .filter(|&i| l1_caps[i] + l2[i] < EXPERTS)
                    .max_by(|&a, &b| {
                        let pa = weights[a] / (l1_caps[a] + l2[a] + 1) as f64;
                        let pb = weights[b] / (l1_caps[b] + l2[b] + 1) as f64;
                        pa.total_cmp(&pb).then_with(|| b.cmp(&a))
                    })
                else {
                    break;
                };
                l2[idx] += 1;
                sum_l2 += 1;
            }
            l2
        }
    };
    Ok((l1_caps, l2_caps))
}

fn parse_env_usize(name: &str) -> Result<Option<usize>> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    trimmed
        .parse::<usize>()
        .map(Some)
        .map_err(|_| Error::Other(format!("invalid {name} value `{trimmed}`")))
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
}

fn resolve_miss_prune_threshold() -> Result<f32> {
    let Ok(raw) = std::env::var("APXINF_INKLING2_MISS_PRUNE") else {
        return Ok(0.0);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let val = trimmed
        .parse::<f32>()
        .map_err(|_| Error::Other(format!("invalid APXINF_INKLING2_MISS_PRUNE `{trimmed}`")))?;
    if !val.is_finite() || !(0.0..=0.25).contains(&val) {
        return Err(Error::Contract(
            "APXINF_INKLING2_MISS_PRUNE must be within 0.0..=0.25",
        ));
    }
    Ok(val)
}

/// Drop only cold disk-miss experts whose normalized routing weight is below
/// `threshold`, while always keeping all resident hits, at least `MISS_PRUNE_MIN_KEEP`
/// experts, and at least `MISS_PRUNE_MIN_WEIGHT_FRAC` of total routing weight.
/// Returns `None` when nothing is pruned; otherwise returns `(kept_ids, renorm_weights, pruned_count)`.
fn prune_low_weight_misses(
    ids: &[u32],
    weights: &[f32],
    is_ram_hit: impl Fn(usize) -> bool,
    threshold: f32,
) -> Option<(Vec<u32>, Vec<f32>, usize)> {
    if threshold <= 0.0 || ids.len() != weights.len() || ids.len() <= MISS_PRUNE_MIN_KEEP {
        return None;
    }
    let total_w: f32 = weights.iter().copied().sum();
    if !(total_w > 0.0) || !total_w.is_finite() {
        return None;
    }

    // Collect candidate disk-miss indices with relative weight below threshold,
    // sorted lightest-first so we always prune the least significant experts first.
    let mut prunable: Vec<(usize, f32)> = ids
        .iter()
        .zip(weights.iter())
        .enumerate()
        .filter(|&(_, (&id, &w))| !is_ram_hit(id as usize) && (w / total_w) < threshold)
        .map(|(i, (_, &w))| (i, w))
        .collect();
    if prunable.is_empty() {
        return None;
    }
    prunable.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut dropped = vec![false; ids.len()];
    let mut kept_count = ids.len();
    let mut kept_w = total_w;
    let mut pruned_count = 0usize;
    for (idx, w) in prunable {
        if kept_count <= MISS_PRUNE_MIN_KEEP {
            break;
        }
        let next_w = kept_w - w;
        if next_w / total_w < MISS_PRUNE_MIN_WEIGHT_FRAC {
            break;
        }
        dropped[idx] = true;
        kept_count -= 1;
        kept_w = next_w;
        pruned_count += 1;
    }
    if pruned_count == 0 {
        return None;
    }
    let scale = total_w / kept_w;
    let mut kept_ids = Vec::with_capacity(kept_count);
    let mut renorm_w = Vec::with_capacity(kept_count);
    for i in 0..ids.len() {
        if !dropped[i] {
            kept_ids.push(ids[i]);
            renorm_w.push(weights[i] * scale);
        }
    }
    Some((kept_ids, renorm_w, pruned_count))
}

fn resolve_slot_capacities(
    resident_bytes: usize,
    num_layers: usize,
    expert_bytes_per_layer: usize,
    has_l3_nvme: bool,
    has_draft: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let avg_l1 = if let Some(requested) = parse_env_usize("APXINF_INKLING2_EXPERT_SLOTS")? {
        if requested == 0 {
            0
        } else if !(TOP_K..=EXPERTS).contains(&requested) {
            return Err(Error::Contract(
                "APXINF_INKLING2_EXPERT_SLOTS must be 0 or within 8..=384",
            ));
        } else {
            requested
        }
    } else {
        let ws = recommended_working_set_size().unwrap_or(0);
        let headroom = (if has_l3_nvme {
            L3_L1_HEADROOM_BYTES
        } else {
            DEFAULT_L1_HEADROOM_BYTES
        }) + if has_draft {
            DRAFT_L1_HEADROOM_BYTES
        } else {
            0
        };
        auto_l1_avg_slots_with_headroom(
            ws,
            resident_bytes,
            num_layers,
            expert_bytes_per_layer,
            headroom,
        )
    };

    let l1_total_bytes = avg_l1
        .saturating_mul(num_layers)
        .saturating_mul(expert_bytes_per_layer);
    let avg_l2 = if avg_l1 == 0 {
        0
    } else if let Some(requested) = parse_env_usize("APXINF_INKLING2_L2_SLOTS")? {
        if requested > EXPERTS {
            return Err(Error::Contract(
                "APXINF_INKLING2_L2_SLOTS must be within 0..=384",
            ));
        }
        requested
    } else if has_l3_nvme {
        // When fast local NVMe L3 (~13 GB/s) backs misses, skip L2 host-RAM
        // victim copies/page-faults and devote the headroom to a larger Metal L1.
        0
    } else {
        let phys = physical_memory_size().unwrap_or(0);
        auto_l2_avg_slots(
            phys,
            resident_bytes,
            l1_total_bytes,
            avg_l1,
            num_layers,
            expert_bytes_per_layer,
        )
    };

    let uniform = env_flag("APXINF_INKLING2_UNIFORM_SLOTS");
    plan_layer_capacities(num_layers, avg_l1, avg_l2, uniform)
}

fn resolve_io_lanes_with_default(default_lanes: usize) -> Result<usize> {
    match parse_env_usize("APXINF_INKLING2_IO_LANES")? {
        Some(lanes) if (1..=16).contains(&lanes) => Ok(lanes),
        Some(_) => Err(Error::Contract(
            "APXINF_INKLING2_IO_LANES must be within 1..=16",
        )),
        None => Ok(default_lanes),
    }
}

fn resolve_io_lanes() -> Result<usize> {
    resolve_io_lanes_with_default(DEFAULT_IO_LANES)
}

fn field_row_bytes(field: &FileRows) -> usize {
    field
        .shape
        .get(1..)
        .unwrap_or(&[])
        .iter()
        .copied()
        .product::<usize>()
        * field.dtype.size_in_bytes()
}

fn build_projections(
    spec: QuantSpec,
    arrays: Vec<Array>,
    global: Option<(Array, Array)>,
) -> Result<(ExpertProjWeight, ExpertProjWeight)> {
    let mut iter = arrays.into_iter();
    let mut next_field = || {
        iter.next()
            .ok_or(Error::Contract("missing Small expert field"))
    };
    let mut make_proj = |global_scale| -> Result<ExpertProjWeight> {
        Ok(ExpertProjWeight {
            weight: next_field()?,
            scales: next_field()?,
            biases: if spec == QuantSpec::AFFINE_Q4_G64 {
                Some(next_field()?)
            } else {
                None
            },
            global_scale,
            mode: spec.mode,
            bits: spec.bits,
            group_size: spec.group_size,
        })
    };
    let (g13, g2) = match global {
        Some((a, b)) => (Some(a), Some(b)),
        None => (None, None),
    };
    Ok((make_proj(g13)?, make_proj(g2)?))
}

pub(super) fn load(
    stream: &Stream,
    dir: &Path,
    config: &Config,
) -> Result<(HashMap<String, Array>, Vec<StreamedExperts>)> {
    let layout = Layout::scan(dir, config)?;
    let nvme_cache_dir = std::env::var("APXINF_INKLING2_NVME_CACHE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let io_lanes = resolve_io_lanes_with_default(if nvme_cache_dir.is_some() {
        L3_DEFAULT_IO_LANES
    } else {
        DEFAULT_IO_LANES
    })?;
    let miss_prune_threshold = resolve_miss_prune_threshold()?;
    let nocache = match std::env::var("APXINF_INKLING2_NOCACHE") {
        Ok(v) if matches!(v.trim(), "0" | "false" | "no" | "off") => false,
        _ => true,
    };
    let files = Rc::new(DirectFiles::open_with_cache(
        stream,
        &layout.paths,
        nocache,
    )?);

    let expert_bytes_per_layer = layout
        .layers
        .first()
        .map(|l| l.fields.iter().map(field_row_bytes).sum::<usize>())
        .unwrap_or(0);

    let (mut fixed, l3) = if let Some(dir_str) = nvme_cache_dir {
        let cache_dir = Path::new(&dir_str);
        let explicit_cache_gb = match parse_env_usize("APXINF_INKLING2_NVME_CACHE_GB")? {
            Some(gb) if (1..=320).contains(&gb) => Some(gb),
            Some(_) => {
                return Err(Error::Contract(
                    "APXINF_INKLING2_NVME_CACHE_GB must be within 1..=320",
                ));
            }
            None => None,
        };
        let fp = checkpoint_fingerprint(
            &layout.paths,
            layout.info.resident_bytes,
            layout.info.expert_bytes,
            expert_bytes_per_layer,
        )?;
        let fixed =
            load_or_cache_resident(stream, cache_dir, fp, &layout.resident, &files, io_lanes)?;
        let l3 = Rc::new(L3NvmeCache::open(
            stream,
            cache_dir,
            explicit_cache_gb,
            DEFAULT_L3_NVME_CACHE_GB,
            expert_bytes_per_layer,
            fp,
            layout.layers.len(),
            EXPERTS,
        )?);
        (fixed, Some(l3))
    } else {
        // Load resident dense text tensors through F_NOCACHE direct I/O so the
        // 6.68 GiB resident load does not leave dead file-backed pages in OS RAM.
        let mut fixed = HashMap::with_capacity(layout.resident.len());
        for chunk in layout.resident.chunks(64) {
            let fields: Vec<_> = chunk
                .iter()
                .map(|(_, t)| {
                    let mut field = t.clone();
                    field.shape.insert(0, 1);
                    field
                })
                .collect();
            let arrays = files.read_rows(&fields, &[0], io_lanes)?;
            for ((name, t), array) in chunk.iter().zip(arrays) {
                fixed.insert(name.clone(), array.reshape(&t.shape)?);
            }
        }
        (fixed, None)
    };

    let has_draft = config.mtp_config.is_some()
        && dir.join(super::draft::DRAFT_FILENAME).is_file()
        && !std::env::var_os("APXINF_INKLING2_DISABLE_MTP").is_some_and(|v| v == "1");
    let (l1_caps, l2_caps) = resolve_slot_capacities(
        layout.info.resident_bytes,
        layout.layers.len(),
        expert_bytes_per_layer,
        l3.is_some(),
        has_draft,
    )?;
    let l1_total_slots: usize = l1_caps.iter().sum();
    let l2_total_slots: usize = l2_caps.iter().sum();

    let stats = Rc::new(StreamStatsInner {
        l1_total_slots,
        l2_total_slots,
        io_lanes,
        l1_pool_bytes: l1_total_slots.saturating_mul(expert_bytes_per_layer),
        l2_max_bytes: l2_total_slots.saturating_mul(expert_bytes_per_layer),
        decode_l1_hits: Cell::new(0),
        decode_l2_hits: Cell::new(0),
        decode_disk_misses: Cell::new(0),
        decode_scratch_bypasses: Cell::new(0),
        decode_pruned_misses: Cell::new(0),
        decode_overlaps: Cell::new(0),
        prefill_fills: Cell::new(0),
        prefill_overflow_reads: Cell::new(0),
        io_ns: Cell::new(0),
        route_sync_ns: Cell::new(0),
        gpu_build_ns: Cell::new(0),
        l3: l3.clone(),
        report_on_drop: env_flag("APXINF_INKLING2_STREAM_STATS"),
    });

    // Scratch bypass defaults to OFF: MoE routing exhibits strong short-term
    // burst locality (`t -> t+1, t+2`), so admitting 1st-hit misses into L1
    // via W-TinyLFU probation outperforms bypassing L1 on both prose and SVG.
    // Kept opt-in (`APXINF_INKLING2_SCRATCH_BYPASS=1`) for ablation.
    let scratch_enabled = env_flag("APXINF_INKLING2_SCRATCH_BYPASS");
    const SHARED_SCRATCH_SLOTS: usize = 16;
    let mut shared_scratch_by_spec: Vec<(QuantSpec, Rc<Vec<SlotArray>>)> = Vec::new();

    let num_layers = layout.layers.len();
    let mut experts = Vec::with_capacity(num_layers);
    for (i, layer) in layout.layers.into_iter().enumerate() {
        let global = if layer.spec == QuantSpec::NVFP4 {
            let mut scale = |proj: &str| {
                fixed
                    .remove(&format!("model.layers.{i}.mlp.experts.{proj}.global_scale"))
                    .ok_or(Error::Contract("missing expert global scale"))
            };
            Some((scale("w13")?, scale("w2")?))
        } else {
            None
        };
        let l1_cap = l1_caps[i];
        let l2_cap = l2_caps[i];
        let layer_expert_bytes: usize = layer.fields.iter().map(field_row_bytes).sum();
        let cache = if l1_cap >= TOP_K {
            let mut pools = Vec::with_capacity(layer.fields.len());
            for field in &layer.fields {
                pools.push(SlotArray::alloc(
                    stream,
                    l1_cap,
                    &field.shape[1..],
                    field.dtype,
                )?);
            }
            let arrays = pools.iter().map(|p| p.array().clone()).collect();
            let (w13, w2) = build_projections(layer.spec, arrays, global.clone())?;
            let slots = ExpertSlots::new(EXPERTS, l1_cap, TOP_K, l1_cap)?;
            let l2 = L2VictimCache::new(l2_cap, layer_expert_bytes);
            Some(RefCell::new(LayerSlotCache {
                pools,
                w13,
                w2,
                slots,
                l2,
            }))
        } else {
            None
        };
        let scratch = if scratch_enabled && cache.is_some() {
            let pools = if let Some((_, existing)) = shared_scratch_by_spec
                .iter()
                .find(|(spec, _)| *spec == layer.spec)
            {
                Rc::clone(existing)
            } else {
                let mut sp = Vec::with_capacity(layer.fields.len());
                for field in &layer.fields {
                    sp.push(SlotArray::alloc(
                        stream,
                        SHARED_SCRATCH_SLOTS,
                        &field.shape[1..],
                        field.dtype,
                    )?);
                }
                let rc = Rc::new(sp);
                shared_scratch_by_spec.push((layer.spec, Rc::clone(&rc)));
                rc
            };
            let arrays = pools.iter().map(|p| p.array().clone()).collect();
            let (w13, w2) = build_projections(layer.spec, arrays, global.clone())?;
            Some(LayerScratchView {
                pools,
                w13,
                w2,
                capacity: SHARED_SCRATCH_SLOTS,
            })
        } else {
            None
        };
        experts.push(StreamedExperts {
            layer_idx: i,
            files: Rc::clone(&files),
            l3: l3.clone(),
            io_lanes,
            miss_prune_threshold,
            layer,
            global,
            cache,
            scratch,
            last_verify_admitted: RefCell::new(Vec::new()),
            stats: Rc::clone(&stats),
        });
    }
    Ok((fixed, experts))
}

// Sort for locality and keep a compact, order-preserving index for gather_qmm.
fn remap(ids: &[u32]) -> Result<(Vec<u32>, Vec<u32>)> {
    if ids.is_empty() || ids.iter().any(|&id| id as usize >= EXPERTS) {
        return Err(Error::Contract("invalid Small router output"));
    }
    let mut unique = ids.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let mut positions = [0u32; EXPERTS];
    for (i, &id) in unique.iter().enumerate() {
        positions[id as usize] = i as u32;
    }
    let local = ids.iter().map(|&id| positions[id as usize]).collect();
    Ok((unique, local))
}

#[derive(Clone, Copy)]
struct RouteEntry {
    orig_pos: usize,
    tok: u32,
    slot: u32,
    expert: u32,
}

fn eval_sorted_routes<F>(
    stream: &Stream,
    flat: &Array,
    hidden: usize,
    w13: &ExpertProjWeight,
    w2: &ExpertProjWeight,
    routes: &mut [RouteEntry],
    pf: bool,
    eval_subset: &mut F,
) -> Result<Array>
where
    F: FnMut(
        &ExpertProjWeight,
        &ExpertProjWeight,
        &Array,
        &Array,
        &Array,
        bool,
        bool,
    ) -> Result<Array>,
{
    routes.sort_unstable_by_key(|r| (r.slot, r.orig_pos));
    let m = routes.len();
    let mut toks = Vec::with_capacity(m);
    let mut slot_ids = Vec::with_capacity(m);
    let mut expert_ids = Vec::with_capacity(m);
    for r in routes.iter() {
        toks.push(r.tok);
        slot_ids.push(r.slot);
        expert_ids.push(r.expert);
    }
    let tok_arr = Array::from_u32(stream, &[m], &toks)?;
    let xe = flat.take(&tok_arr, 0)?.reshape(&[m, 1, hidden])?;
    let slot_arr = Array::from_u32(stream, &[m], &slot_ids)?;
    let expert_arr = Array::from_u32(stream, &[m], &expert_ids)?;
    let z = eval_subset(w13, w2, &xe, &slot_arr, &expert_arr, true, pf)?;
    z.reshape(&[m, hidden])
}

impl StreamedExperts {
    /// Demote newly L1-admitted experts from the last multi-token verify pass
    /// that were ONLY requested by rejected draft tokens (`min_tok > accepted`),
    /// so they are evicted first on the next miss instead of evicting hot L1 experts.
    pub(super) fn demote_rejected_misses(&self, accepted: usize) {
        let mut admitted = self.last_verify_admitted.borrow_mut();
        if admitted.is_empty() {
            return;
        }
        let rejected: Vec<usize> = admitted
            .drain(..)
            .filter_map(|(exp, min_tok)| (min_tok > accepted).then_some(exp))
            .collect();
        if rejected.is_empty() {
            return;
        }
        if let Some(cache_cell) = &self.cache {
            cache_cell.borrow_mut().slots.demote_rejected(&rejected);
        }
    }

    /// Populate L1 `pools` for `writes` AND optional shared scratch `scratch_reqs`
    /// (`&[(expert_id, scratch_slot)]`) in ONE single parallel `F_NOCACHE` I/O batch.
    /// Returns `(l2_hits, disk_misses)` where `disk_misses` includes both L1 and scratch.
    fn fill_layer_and_scratch_with_l2(
        &self,
        pools: &[SlotArray],
        l2: &mut L2VictimCache,
        writes: &[Fill],
        scratch_pools: &[SlotArray],
        scratch_reqs: &[(usize, usize)],
    ) -> Result<(usize, usize)> {
        if writes.is_empty() && scratch_reqs.is_empty() {
            return Ok((0, 0));
        }
        let mut l2_hits = 0usize;
        let mut disk_fills = Vec::with_capacity(writes.len());
        for &fill in writes {
            if l2.promote_into_l1(pools, fill.expert, fill.slot, fill.evicted)? {
                l2_hits += 1;
            } else {
                if let Some(ev) = fill.evicted {
                    l2.demote_from_pools(pools, ev, fill.slot)?;
                }
                disk_fills.push(fill);
            }
        }
        let disk_misses = disk_fills.len() + scratch_reqs.len();
        if disk_misses > 0 {
            let t0 = Instant::now();
            let mut source_l1: Vec<Fill> = Vec::with_capacity(disk_fills.len());
            let mut source_scratch: Vec<(usize, usize)> = Vec::with_capacity(scratch_reqs.len());
            if let Some(l3) = &self.l3 {
                let reqs_a: Vec<(usize, usize)> =
                    disk_fills.iter().map(|f| (f.expert, f.slot)).collect();
                let (flags_a, flags_b) = l3.fill_hits_dual(
                    self.layer_idx,
                    pools,
                    &reqs_a,
                    scratch_pools,
                    scratch_reqs,
                    self.io_lanes,
                )?;
                for (fill, hit) in disk_fills.into_iter().zip(flags_a) {
                    if !hit {
                        source_l1.push(fill);
                    }
                }
                for (&req, hit) in scratch_reqs.iter().zip(flags_b) {
                    if !hit {
                        source_scratch.push(req);
                    }
                }
            } else {
                source_l1 = disk_fills;
                source_scratch.extend_from_slice(scratch_reqs);
            }
            if !source_l1.is_empty() || !source_scratch.is_empty() {
                let mut slot_writes = Vec::with_capacity(
                    (source_l1.len() + source_scratch.len()) * self.layer.fields.len(),
                );
                for fill in &source_l1 {
                    let source_row = u32::try_from(fill.expert)
                        .map_err(|_| Error::Contract("expert id overflow"))?;
                    for (field, pool) in self.layer.fields.iter().zip(pools.iter()) {
                        slot_writes.push(SlotWrite {
                            tensor: field,
                            source_row,
                            target: pool,
                            target_slot: fill.slot,
                        });
                    }
                }
                for &(exp, sslot) in &source_scratch {
                    let source_row = u32::try_from(exp)
                        .map_err(|_| Error::Contract("expert id overflow"))?;
                    for (field, pool) in self.layer.fields.iter().zip(scratch_pools.iter()) {
                        slot_writes.push(SlotWrite {
                            tensor: field,
                            source_row,
                            target: pool,
                            target_slot: sslot,
                        });
                    }
                }
                self.files.fill_slots(&slot_writes, self.io_lanes)?;
                if let Some(l3) = &self.l3 {
                    for fill in &source_l1 {
                        l3.enqueue_from_pools(self.layer_idx, fill.expert, pools, fill.slot)?;
                    }
                    for &(exp, sslot) in &source_scratch {
                        l3.enqueue_from_pools(self.layer_idx, exp, scratch_pools, sslot)?;
                    }
                }
            }
            let elapsed = t0.elapsed().as_nanos() as u64;
            self.stats
                .io_ns
                .set(self.stats.io_ns.get().saturating_add(elapsed));
        }
        Ok((l2_hits, disk_misses))
    }

    /// Populate L1 `pools` for `writes`: satisfy L2 hits in unified RAM first
    /// (swapping evicted L1 victims into L2 in-place), demote remaining evicted
    /// victims to L2, and issue one sorted direct `F_NOCACHE` batch for true
    /// disk misses. Returns `(l2_hits, disk_misses)`.
    fn fill_layer_slots_with_l2(
        &self,
        pools: &[SlotArray],
        l2: &mut L2VictimCache,
        writes: &[Fill],
    ) -> Result<(usize, usize)> {
        self.fill_layer_and_scratch_with_l2(pools, l2, writes, &[], &[])
    }

    fn read_temp_slot_pools(
        &self,
        stream: &Stream,
        unique: &[u32],
    ) -> Result<(Vec<SlotArray>, ExpertProjWeight, ExpertProjWeight)> {
        let t0 = Instant::now();
        let pools = if let Some(l3) = &self.l3 {
            let mut pools = Vec::with_capacity(self.layer.fields.len());
            for field in &self.layer.fields {
                pools.push(SlotArray::alloc(
                    stream,
                    unique.len(),
                    &field.shape[1..],
                    field.dtype,
                )?);
            }
            let reqs: Vec<(usize, usize)> = unique
                .iter()
                .enumerate()
                .map(|(slot, &id)| (id as usize, slot))
                .collect();
            let hit_flags = l3.fill_hits(self.layer_idx, &pools, &reqs, self.io_lanes)?;
            let mut source_reqs: Vec<(u32, usize)> = Vec::new();
            for ((&id, hit), slot) in unique.iter().zip(hit_flags).zip(0usize..) {
                if !hit {
                    source_reqs.push((id, slot));
                }
            }
            if !source_reqs.is_empty() {
                let mut writes = Vec::with_capacity(source_reqs.len() * self.layer.fields.len());
                for &(id, slot) in &source_reqs {
                    for (field, pool) in self.layer.fields.iter().zip(pools.iter()) {
                        writes.push(SlotWrite {
                            tensor: field,
                            source_row: id,
                            target: pool,
                            target_slot: slot,
                        });
                    }
                }
                self.files.fill_slots(&writes, self.io_lanes)?;
                for &(id, slot) in &source_reqs {
                    l3.enqueue_from_pools(self.layer_idx, id as usize, &pools, slot)?;
                }
            }
            pools
        } else {
            self.files
                .read_rows_as_slots(&self.layer.fields, unique, self.io_lanes)?
        };
        let elapsed = t0.elapsed().as_nanos() as u64;
        self.stats
            .io_ns
            .set(self.stats.io_ns.get().saturating_add(elapsed));
        let arrays = pools.iter().map(|p| p.array().clone()).collect();
        let (w13, w2) = build_projections(self.layer.spec, arrays, self.global.clone())?;
        Ok((pools, w13, w2))
    }

    /// Single-token decode fast path that overlaps NOT ONLY hit expert GEMMs
    /// (`w13+swiglu+w2`) but also hit-side weighted `moe_combine_rows` inside
    /// `stream.async_eval` before NVMe reads, eliminating post-I/O `concat`,
    /// `inv`, `gs.take`, and `moe_combine_sorted` overhead.
    pub(super) fn run_moe_decode_combined<F, C>(
        &self,
        stream: &Stream,
        flat: &Array,
        indices: &Array,
        weights: &Array,
        mut eval_subset: F,
        mut combine_subset: C,
    ) -> Result<Array>
    where
        F: FnMut(
            &ExpertProjWeight,
            &ExpertProjWeight,
            &Array,
            &Array,
            &Array,
            bool,
            bool,
        ) -> Result<Array>,
        C: FnMut(&Array, &Array, &Array, Option<&Array>) -> Result<Array>,
    {
        let t_sync = Instant::now();
        let raw_ids = indices.to_u32_vec_ready()?;
        self.stats.route_sync_ns.set(
            self.stats
                .route_sync_ns
                .get()
                .saturating_add(t_sync.elapsed().as_nanos() as u64),
        );
        if raw_ids.is_empty() || raw_ids.iter().any(|&id| id as usize >= EXPERTS) {
            return Err(Error::Contract("invalid Small router output"));
        }
        let hidden = flat.shape()[1];
        let w2_global_scale = self.global.as_ref().map(|(_, g2)| g2.clone());

        let Some(cache_cell) = &self.cache else {
            let out = self.run_uncached(
                stream,
                flat,
                indices,
                &raw_ids,
                1,
                hidden,
                indices.shape()[1],
                false,
                w2_global_scale,
                &mut eval_subset,
            )?;
            return combine_subset(&out.z, weights, indices, out.w2_global_scale.as_ref());
        };

        let xe = flat.reshape(&[1, 1, 1, hidden])?;
        let mut cache = cache_cell.borrow_mut();
        let LayerSlotCache {
            pools,
            w13,
            w2,
            slots,
            l2,
        } = &mut *cache;

        let mut raw_w_cache: Option<Vec<f32>> = None;
        let mut effective_route: Option<(Array, Array)> = None;
        let active_ids: Vec<u32> = if self.miss_prune_threshold > 0.0
            && raw_ids
                .iter()
                .any(|&id| !slots.is_resident(id as usize) && !l2.contains(id as usize))
        {
            let raw_w = weights.to_f32_vec_ready()?;
            if let Some((kept_ids, renorm_w, pruned)) = prune_low_weight_misses(
                &raw_ids,
                &raw_w,
                |id| slots.is_resident(id) || l2.contains(id),
                self.miss_prune_threshold,
            ) {
                self.stats
                    .decode_pruned_misses
                    .set(self.stats.decode_pruned_misses.get() + pruned as u64);
                let k_len = kept_ids.len();
                let eff_inds = Array::from_u32(stream, &[1, k_len], &kept_ids)?;
                let eff_w = Array::from_f32(stream, &[1, k_len], &renorm_w)?;
                effective_route = Some((eff_inds, eff_w));
                raw_w_cache = Some(renorm_w);
                kept_ids
            } else {
                raw_w_cache = Some(raw_w);
                raw_ids
            }
        } else {
            raw_ids
        };
        let ids_usize: Vec<usize> = active_ids.iter().map(|&id| id as usize).collect();

        // Zero-pollution L1 bypass for single-token decode: first-time 1-hit
        // cold misses (`!resident && !l2 && free==0 && !has_ghost_history`)
        // read into the shared scratch pool instead of evicting proven hot L1
        // experts, while recording ghost history so a 2nd hit promotes cleanly.
        let mut scratch_routes: Vec<(usize, usize, usize)> = Vec::new(); // (orig_idx, expert, scratch_slot)
        let mut l1_orig_indices: Vec<usize> = Vec::with_capacity(ids_usize.len());
        let mut l1_ids: Vec<usize> = Vec::with_capacity(ids_usize.len());
        if let Some(sc) = &self.scratch {
            if slots.free_len() == 0 {
                for (idx, &id) in ids_usize.iter().enumerate() {
                    if !slots.is_resident(id)
                        && !l2.contains(id)
                        && !slots.has_ghost_history(id)
                        && scratch_routes.len() < sc.capacity
                    {
                        let sslot = scratch_routes.len();
                        scratch_routes.push((idx, id, sslot));
                    } else {
                        l1_orig_indices.push(idx);
                        l1_ids.push(id);
                    }
                }
            } else {
                for (idx, &id) in ids_usize.iter().enumerate() {
                    l1_orig_indices.push(idx);
                    l1_ids.push(id);
                }
            }
        } else {
            for (idx, &id) in ids_usize.iter().enumerate() {
                l1_orig_indices.push(idx);
                l1_ids.push(id);
            }
        }
        let scratch_reqs: Vec<(usize, usize)> = scratch_routes
            .iter()
            .map(|&(_, exp, sslot)| (exp, sslot))
            .collect();
        if !scratch_routes.is_empty() {
            for &(_, exp, _) in &scratch_routes {
                slots.record_ghost_miss(exp);
            }
            self.stats.decode_scratch_bypasses.set(
                self.stats.decode_scratch_bypasses.get() + scratch_routes.len() as u64,
            );
        }

        let will_hit_disk = !scratch_reqs.is_empty()
            || l1_ids
                .iter()
                .any(|&id| !slots.is_resident(id) && !l2.contains(id));

        let mut m_hit: Option<Array> = None;
        let mut step_l2_hits = 0usize;
        let mut step_disk_misses = 0usize;
        let mut scratch_filled = false;
        let split = slots.ensure_split(
            &l1_ids,
            Phase::Decode,
            |hit_routes: &[RouteSlot]| {
                if will_hit_disk && hit_routes.len() < ids_usize.len() {
                    let w_vec = match &raw_w_cache {
                        Some(v) => v.as_slice(),
                        None => {
                            let v = weights.to_f32_vec_ready()?;
                            raw_w_cache = Some(v);
                            raw_w_cache.as_deref().unwrap()
                        }
                    };
                    let m_len = hit_routes.len();
                    let hit_slots: Vec<u32> = hit_routes.iter().map(|r| r.slot as u32).collect();
                    let hit_experts: Vec<u32> =
                        hit_routes.iter().map(|r| r.expert as u32).collect();
                    let hit_weights: Vec<f32> = hit_routes
                        .iter()
                        .map(|r| w_vec[l1_orig_indices[r.index]])
                        .collect();
                    let slot_arr = Array::from_u32(stream, &[1, m_len], &hit_slots)?;
                    let exp_arr = Array::from_u32(stream, &[1, m_len], &hit_experts)?;
                    let w_arr = Array::from_f32(stream, &[1, m_len], &hit_weights)?;
                    let t_gpu = Instant::now();
                    let zh = eval_subset(w13, w2, &xe, &slot_arr, &exp_arr, false, false)?;
                    let mh = combine_subset(&zh, &w_arr, &exp_arr, w2_global_scale.as_ref())?;
                    // Hide BOTH hit expert GEMMs AND hit weighted combine behind NVMe I/O.
                    stream.async_eval(std::slice::from_ref(&mh))?;
                    self.stats.gpu_build_ns.set(
                        self.stats
                            .gpu_build_ns
                            .get()
                            .saturating_add(t_gpu.elapsed().as_nanos() as u64),
                    );
                    m_hit = Some(mh);
                    self.stats
                        .decode_overlaps
                        .set(self.stats.decode_overlaps.get() + 1);
                }
                Ok(())
            },
            |writes| {
                let sc_pools: &[SlotArray] = self
                    .scratch
                    .as_ref()
                    .map(|s| s.pools.as_slice())
                    .unwrap_or(&[]);
                let sc_reqs = if !scratch_filled {
                    scratch_filled = true;
                    scratch_reqs.as_slice()
                } else {
                    &[]
                };
                let (h2, dm) = self.fill_layer_and_scratch_with_l2(
                    pools, l2, writes, sc_pools, sc_reqs,
                )?;
                step_l2_hits += h2;
                step_disk_misses += dm;
                Ok(())
            },
        )?;
        if !scratch_reqs.is_empty() && !scratch_filled {
            let sc_pools = self.scratch.as_ref().unwrap().pools.as_slice();
            let (h2, dm) =
                self.fill_layer_and_scratch_with_l2(pools, l2, &[], sc_pools, &scratch_reqs)?;
            step_l2_hits += h2;
            step_disk_misses += dm;
        }

        self.stats
            .decode_l1_hits
            .set(self.stats.decode_l1_hits.get() + split.hits.len() as u64);
        self.stats
            .decode_l2_hits
            .set(self.stats.decode_l2_hits.get() + step_l2_hits as u64);
        self.stats
            .decode_disk_misses
            .set(self.stats.decode_disk_misses.get() + step_disk_misses as u64);

        if !scratch_routes.is_empty() || m_hit.is_some() {
            let w_vec = match &raw_w_cache {
                Some(v) => v.as_slice(),
                None => {
                    let v = weights.to_f32_vec_ready()?;
                    raw_w_cache = Some(v);
                    raw_w_cache.as_deref().unwrap()
                }
            };
            let mut acc = m_hit;
            if !split.misses.is_empty() {
                let m_miss = split.misses.len();
                let miss_slots: Vec<u32> = split.misses.iter().map(|r| r.slot as u32).collect();
                let miss_experts: Vec<u32> = split.misses.iter().map(|r| r.expert as u32).collect();
                let miss_weights: Vec<f32> = split
                    .misses
                    .iter()
                    .map(|r| w_vec[l1_orig_indices[r.index]])
                    .collect();
                let slot_arr = Array::from_u32(stream, &[1, m_miss], &miss_slots)?;
                let exp_arr = Array::from_u32(stream, &[1, m_miss], &miss_experts)?;
                let w_arr = Array::from_f32(stream, &[1, m_miss], &miss_weights)?;
                let zm = eval_subset(w13, w2, &xe, &slot_arr, &exp_arr, false, false)?;
                let mm = combine_subset(&zm, &w_arr, &exp_arr, w2_global_scale.as_ref())?;
                acc = Some(match acc {
                    Some(prev) => prev.add(&mm)?,
                    None => mm,
                });
            }
            if !scratch_routes.is_empty() {
                let sc = self.scratch.as_ref().unwrap();
                let m_sc = scratch_routes.len();
                let sc_slots: Vec<u32> = scratch_routes.iter().map(|r| r.2 as u32).collect();
                let sc_experts: Vec<u32> = scratch_routes.iter().map(|r| r.1 as u32).collect();
                let sc_weights: Vec<f32> = scratch_routes.iter().map(|r| w_vec[r.0]).collect();
                let slot_arr = Array::from_u32(stream, &[1, m_sc], &sc_slots)?;
                let exp_arr = Array::from_u32(stream, &[1, m_sc], &sc_experts)?;
                let w_arr = Array::from_f32(stream, &[1, m_sc], &sc_weights)?;
                let zs = eval_subset(&sc.w13, &sc.w2, &xe, &slot_arr, &exp_arr, false, false)?;
                let ms = combine_subset(&zs, &w_arr, &exp_arr, w2_global_scale.as_ref())?;
                acc = Some(match acc {
                    Some(prev) => prev.add(&ms)?,
                    None => ms,
                });
            }
            if let Some(res) = acc {
                return Ok(res);
            }
        }

        let (eff_inds_ref, eff_w_ref) = effective_route
            .as_ref()
            .map(|(i, w)| (i, w))
            .unwrap_or((indices, weights));
        let slot_ids: Vec<u32> = split.slots.iter().map(|&s| s as u32).collect();
        let slot_arr = Array::from_u32(stream, eff_inds_ref.shape(), &slot_ids)?;
        let z = eval_subset(w13, w2, &xe, &slot_arr, eff_inds_ref, false, false)?;
        combine_subset(&z, eff_w_ref, eff_inds_ref, w2_global_scale.as_ref())
    }

    /// Execute one streamed MoE layer using three-tier resident/NVMe slots,
    /// direct `F_NOCACHE` fills, and async GPU/IO hit/miss overlap.
    pub(super) fn run_moe<F>(
        &self,
        stream: &Stream,
        flat: &Array,
        indices: &Array,
        weights: &Array,
        pf: bool,
        mut eval_subset: F,
    ) -> Result<StreamedMoeOutput>
    where
        F: FnMut(
            &ExpertProjWeight,
            &ExpertProjWeight,
            &Array,
            &Array,
            &Array,
            bool,
            bool,
        ) -> Result<Array>,
    {
        let n_tokens = flat.shape()[0];
        let t_sync = Instant::now();
        let raw_ids = if !pf {
            indices.to_u32_vec_ready()?
        } else {
            indices.to_u32_vec()?
        };
        self.stats.route_sync_ns.set(
            self.stats
                .route_sync_ns
                .get()
                .saturating_add(t_sync.elapsed().as_nanos() as u64),
        );
        if raw_ids.is_empty() || raw_ids.iter().any(|&id| id as usize >= EXPERTS) {
            return Err(Error::Contract("invalid Small router output"));
        }
        let hidden = flat.shape()[1];
        let top_k = indices.shape()[1];
        let total = raw_ids.len();
        let w2_global_scale = self.global.as_ref().map(|(_, g2)| g2.clone());

        let Some(cache_cell) = &self.cache else {
            return self.run_uncached(
                stream,
                flat,
                indices,
                &raw_ids,
                n_tokens,
                hidden,
                top_k,
                pf,
                w2_global_scale,
                &mut eval_subset,
            );
        };

        if n_tokens == 1 {
            return self.run_cached_decode(
                stream,
                flat,
                indices,
                weights,
                &raw_ids,
                hidden,
                cache_cell,
                w2_global_scale,
                &mut eval_subset,
            );
        }

        self.run_cached_multitoken(
            stream,
            flat,
            indices,
            weights,
            &raw_ids,
            n_tokens,
            hidden,
            top_k,
            total,
            pf,
            cache_cell,
            w2_global_scale,
            &mut eval_subset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_uncached<F>(
        &self,
        stream: &Stream,
        flat: &Array,
        indices: &Array,
        raw_ids: &[u32],
        n_tokens: usize,
        hidden: usize,
        top_k: usize,
        pf: bool,
        w2_global_scale: Option<Array>,
        eval_subset: &mut F,
    ) -> Result<StreamedMoeOutput>
    where
        F: FnMut(
            &ExpertProjWeight,
            &ExpertProjWeight,
            &Array,
            &Array,
            &Array,
            bool,
            bool,
        ) -> Result<Array>,
    {
        let (unique, local) = remap(raw_ids)?;
        if n_tokens == 1 {
            self.stats
                .decode_disk_misses
                .set(self.stats.decode_disk_misses.get() + unique.len() as u64);
        } else {
            self.stats
                .prefill_overflow_reads
                .set(self.stats.prefill_overflow_reads.get() + unique.len() as u64);
        }
        let (_pools, w13, w2) = self.read_temp_slot_pools(stream, &unique)?;
        if raw_ids.len() >= 64 {
            let mut routes: Vec<RouteEntry> = raw_ids
                .iter()
                .zip(local.iter())
                .enumerate()
                .map(|(p, (&expert, &slot))| RouteEntry {
                    orig_pos: p,
                    tok: (p / top_k) as u32,
                    slot,
                    expert,
                })
                .collect();
            let z = eval_sorted_routes(
                stream,
                flat,
                hidden,
                &w13,
                &w2,
                &mut routes,
                pf,
                eval_subset,
            )?;
            let mut inv = vec![0u32; routes.len()];
            for (sorted_pos, r) in routes.iter().enumerate() {
                inv[r.orig_pos] = sorted_pos as u32;
            }
            let inv_arr = Array::from_u32(stream, &[inv.len()], &inv)?;
            Ok(StreamedMoeOutput {
                z,
                inv: Some(inv_arr),
                w2_global_scale,
                effective_route: None,
            })
        } else {
            let xe = flat.reshape(&[n_tokens, 1, 1, hidden])?;
            let slot_arr = Array::from_u32(stream, indices.shape(), &local)?;
            let z = eval_subset(&w13, &w2, &xe, &slot_arr, indices, false, false)?;
            Ok(StreamedMoeOutput {
                z,
                inv: None,
                w2_global_scale,
                effective_route: None,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_decode<F>(
        &self,
        stream: &Stream,
        flat: &Array,
        indices: &Array,
        weights: &Array,
        raw_ids: &[u32],
        hidden: usize,
        cache_cell: &RefCell<LayerSlotCache>,
        w2_global_scale: Option<Array>,
        eval_subset: &mut F,
    ) -> Result<StreamedMoeOutput>
    where
        F: FnMut(
            &ExpertProjWeight,
            &ExpertProjWeight,
            &Array,
            &Array,
            &Array,
            bool,
            bool,
        ) -> Result<Array>,
    {
        let xe = flat.reshape(&[1, 1, 1, hidden])?;
        let mut cache = cache_cell.borrow_mut();
        let LayerSlotCache {
            pools,
            w13,
            w2,
            slots,
            l2,
        } = &mut *cache;

        // Opt-in cache-aware low-weight miss skipping (default threshold 0.0 = disabled/lossless).
        let mut effective_route: Option<(Array, Array)> = None;
        let active_ids: Vec<u32> = if self.miss_prune_threshold > 0.0
            && raw_ids
                .iter()
                .any(|&id| !slots.is_resident(id as usize) && !l2.contains(id as usize))
        {
            let raw_w = weights.to_f32_vec_ready()?;
            if let Some((kept_ids, renorm_w, pruned)) = prune_low_weight_misses(
                raw_ids,
                &raw_w,
                |id| slots.is_resident(id) || l2.contains(id),
                self.miss_prune_threshold,
            ) {
                self.stats
                    .decode_pruned_misses
                    .set(self.stats.decode_pruned_misses.get() + pruned as u64);
                let k_len = kept_ids.len();
                let eff_inds = Array::from_u32(stream, &[1, k_len], &kept_ids)?;
                let eff_w = Array::from_f32(stream, &[1, k_len], &renorm_w)?;
                effective_route = Some((eff_inds, eff_w));
                kept_ids
            } else {
                raw_ids.to_vec()
            }
        } else {
            raw_ids.to_vec()
        };
        let ids_usize: Vec<usize> = active_ids.iter().map(|&id| id as usize).collect();

        // Only split into async hit compute + miss fill when at least one
        // missing expert actually requires a slow disk read (not an L2 RAM hit).
        let will_hit_disk = ids_usize
            .iter()
            .any(|&id| !slots.is_resident(id) && !l2.contains(id));

        let mut z_hit: Option<Array> = None;
        let mut step_l2_hits = 0usize;
        let mut step_disk_misses = 0usize;
        let split = slots.ensure_split(
            &ids_usize,
            Phase::Decode,
            |hit_routes: &[RouteSlot]| {
                if will_hit_disk && hit_routes.len() < ids_usize.len() {
                    let m_hit = hit_routes.len();
                    let hit_slots: Vec<u32> = hit_routes.iter().map(|r| r.slot as u32).collect();
                    let hit_experts: Vec<u32> =
                        hit_routes.iter().map(|r| r.expert as u32).collect();
                    let slot_arr = Array::from_u32(stream, &[1, m_hit], &hit_slots)?;
                    let exp_arr = Array::from_u32(stream, &[1, m_hit], &hit_experts)?;
                    let t_gpu = Instant::now();
                    let zh = eval_subset(w13, w2, &xe, &slot_arr, &exp_arr, false, false)?;
                    // Launch Metal compute for resident L1 hits immediately so
                    // GPU work overlaps the upcoming F_NOCACHE SSD reads into
                    // strictly disjoint victim slots.
                    stream.async_eval(std::slice::from_ref(&zh))?;
                    self.stats.gpu_build_ns.set(
                        self.stats
                            .gpu_build_ns
                            .get()
                            .saturating_add(t_gpu.elapsed().as_nanos() as u64),
                    );
                    z_hit = Some(zh);
                    self.stats
                        .decode_overlaps
                        .set(self.stats.decode_overlaps.get() + 1);
                }
                Ok(())
            },
            |writes| {
                let (h2, dm) = self.fill_layer_slots_with_l2(pools, l2, writes)?;
                step_l2_hits += h2;
                step_disk_misses += dm;
                Ok(())
            },
        )?;

        self.stats
            .decode_l1_hits
            .set(self.stats.decode_l1_hits.get() + split.hits.len() as u64);
        self.stats
            .decode_l2_hits
            .set(self.stats.decode_l2_hits.get() + step_l2_hits as u64);
        self.stats
            .decode_disk_misses
            .set(self.stats.decode_disk_misses.get() + step_disk_misses as u64);

        if let Some(zh) = z_hit {
            let m_hit = split.hits.len();
            let m_miss = split.misses.len();
            let miss_slots: Vec<u32> = split.misses.iter().map(|r| r.slot as u32).collect();
            let miss_experts: Vec<u32> = split.misses.iter().map(|r| r.expert as u32).collect();
            let slot_arr = Array::from_u32(stream, &[1, m_miss], &miss_slots)?;
            let exp_arr = Array::from_u32(stream, &[1, m_miss], &miss_experts)?;
            let zm = eval_subset(w13, w2, &xe, &slot_arr, &exp_arr, false, false)?;
            let zh_flat = zh.reshape(&[m_hit, hidden])?;
            let zm_flat = zm.reshape(&[m_miss, hidden])?;
            let z_all = Array::concat(&[&zh_flat, &zm_flat], 0)?;
            let mut inv = vec![0u32; active_ids.len()];
            for (pos, h) in split.hits.iter().enumerate() {
                inv[h.index] = pos as u32;
            }
            for (pos, m) in split.misses.iter().enumerate() {
                inv[m.index] = (m_hit + pos) as u32;
            }
            let inv_arr = Array::from_u32(stream, &[inv.len()], &inv)?;
            Ok(StreamedMoeOutput {
                z: z_all,
                inv: Some(inv_arr),
                w2_global_scale,
                effective_route,
            })
        } else {
            let eff_inds_ref = effective_route.as_ref().map(|(i, _)| i).unwrap_or(indices);
            let slot_ids: Vec<u32> = split.slots.iter().map(|&s| s as u32).collect();
            let slot_arr = Array::from_u32(stream, eff_inds_ref.shape(), &slot_ids)?;
            let z = eval_subset(w13, w2, &xe, &slot_arr, eff_inds_ref, false, false)?;
            Ok(StreamedMoeOutput {
                z,
                inv: None,
                w2_global_scale,
                effective_route,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_multitoken<F>(
        &self,
        stream: &Stream,
        flat: &Array,
        indices: &Array,
        weights: &Array,
        raw_ids: &[u32],
        n_tokens: usize,
        hidden: usize,
        top_k: usize,
        total: usize,
        pf: bool,
        cache_cell: &RefCell<LayerSlotCache>,
        w2_global_scale: Option<Array>,
        eval_subset: &mut F,
    ) -> Result<StreamedMoeOutput>
    where
        F: FnMut(
            &ExpertProjWeight,
            &ExpertProjWeight,
            &Array,
            &Array,
            &Array,
            bool,
            bool,
        ) -> Result<Array>,
    {
        let mut counts = [0u32; EXPERTS];
        let mut unique = Vec::new();
        for &id in raw_ids {
            let idx = id as usize;
            if counts[idx] == 0 {
                unique.push(id);
            }
            counts[idx] += 1;
        }

        let mut cache = cache_cell.borrow_mut();
        let LayerSlotCache {
            pools,
            w13,
            w2,
            slots,
            l2,
        } = &mut *cache;

        // Speculative decode verify fast path (`!pf`, 2..=9 tokens, all unique
        // experts fit in L1): use `slots.ensure_split` with `Phase::Decode` so
        // GPU compute on L1 hits overlaps L3/SSD fills directly into L1 with
        // zero temporary buffer allocation and warm L1 recency updates.
        if !pf && n_tokens <= 9 && unique.len() <= slots.capacity() {
            // Opt-in batch-aware low-weight miss pruning for multi-token verify
            // (`miss_prune_threshold == 0.0` by default = 100% lossless). An
            // expert is treated as free if it is already in L1/L2 OR any token
            // in the verify batch assigns it weight >= threshold; only cold
            // misses below threshold across the entire batch are pruned per
            // token (always preserving >= 4 experts and >= 65% weight).
            let mut active_raw_ids = raw_ids.to_vec();
            let mut effective_route: Option<(Array, Array)> = None;
            if self.miss_prune_threshold > 0.0
                && unique
                    .iter()
                    .any(|&id| !slots.is_resident(id as usize) && !l2.contains(id as usize))
            {
                let raw_w = weights.to_f32_vec_ready()?;
                let mut free_exp = [false; EXPERTS];
                for tok in 0..n_tokens {
                    let base = tok * top_k;
                    let tok_ids = &raw_ids[base..base + top_k];
                    let tok_w = &raw_w[base..base + top_k];
                    let total_w: f32 = tok_w.iter().copied().sum();
                    for (&id, &w) in tok_ids.iter().zip(tok_w.iter()) {
                        let e = id as usize;
                        let frac = if total_w > 0.0 { w / total_w } else { 1.0 };
                        if slots.is_resident(e)
                            || l2.contains(e)
                            || frac >= self.miss_prune_threshold
                        {
                            free_exp[e] = true;
                        }
                    }
                }
                let mut eff_w = raw_w.clone();
                let mut pruned_total = 0usize;
                for tok in 0..n_tokens {
                    let base = tok * top_k;
                    let tok_ids = &raw_ids[base..base + top_k];
                    let tok_w = &raw_w[base..base + top_k];
                    let total_w: f32 = tok_w.iter().copied().sum();
                    if !(total_w > 0.0) || !total_w.is_finite() {
                        continue;
                    }
                    let mut cands: Vec<(usize, f32)> = tok_ids
                        .iter()
                        .zip(tok_w.iter())
                        .enumerate()
                        .filter(|&(_, (&id, &w))| {
                            !free_exp[id as usize] && (w / total_w) < self.miss_prune_threshold
                        })
                        .map(|(j, (_, &w))| (j, w))
                        .collect();
                    if cands.is_empty() {
                        continue;
                    }
                    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
                    let mut dropped = [false; TOP_K];
                    let mut kept_count = top_k;
                    let mut kept_w = total_w;
                    let mut tok_pruned = 0usize;
                    let min_kept_w = total_w * MISS_PRUNE_MIN_WEIGHT_FRAC;
                    for (j, w) in cands {
                        if kept_count <= MISS_PRUNE_MIN_KEEP || kept_w - w < min_kept_w {
                            break;
                        }
                        dropped[j] = true;
                        kept_count -= 1;
                        kept_w -= w;
                        tok_pruned += 1;
                    }
                    if tok_pruned > 0 {
                        pruned_total += tok_pruned;
                        let anchor_exp = (0..top_k)
                            .find(|&j| !dropped[j])
                            .map(|j| tok_ids[j])
                            .unwrap_or(tok_ids[0]);
                        let scale = total_w / kept_w;
                        for j in 0..top_k {
                            if dropped[j] {
                                // Redirect pruned route to an already-kept expert with
                                // zero weight so no NVMe read occurs and combine output
                                // is unchanged.
                                active_raw_ids[base + j] = anchor_exp;
                                eff_w[base + j] = 0.0;
                            } else {
                                eff_w[base + j] = tok_w[j] * scale;
                            }
                        }
                    }
                }
                if pruned_total > 0 {
                    self.stats
                        .decode_pruned_misses
                        .set(self.stats.decode_pruned_misses.get() + pruned_total as u64);
                    counts.fill(0);
                    unique.clear();
                    for &id in &active_raw_ids {
                        let idx = id as usize;
                        if counts[idx] == 0 {
                            unique.push(id);
                        }
                        counts[idx] += 1;
                    }
                    let eff_inds_arr = Array::from_u32(stream, indices.shape(), &active_raw_ids)?;
                    let eff_w_arr = Array::from_f32(stream, weights.shape(), &eff_w)?;
                    effective_route = Some((eff_inds_arr, eff_w_arr));
                }
            }

            let raw_ids = active_raw_ids.as_slice();
            let mut min_tok = [usize::MAX; EXPERTS];
            for (p, &id) in raw_ids.iter().enumerate() {
                let tok = p / top_k;
                let e = id as usize;
                if tok < min_tok[e] {
                    min_tok[e] = tok;
                }
            }
            let unique_usize: Vec<usize> = unique.iter().map(|&id| id as usize).collect();

            // Zero-pollution L1 bypass for multi-token verify: first-time 1-hit
            // cold misses (`!resident && !l2 && free==0 && !has_ghost_history && count==1`)
            // read into the shared scratch pool instead of evicting proven hot L1
            // experts, while recording ghost history for immediate promotion on a 2nd hit.
            let mut l1_unique: Vec<usize> = Vec::with_capacity(unique_usize.len());
            let mut scratch_reqs: Vec<(usize, usize)> = Vec::new();
            let mut scratch_slot_of_exp = [u32::MAX; EXPERTS];
            if let Some(sc) = &self.scratch {
                if slots.free_len() == 0 {
                    for &id in &unique_usize {
                        if !slots.is_resident(id)
                            && !l2.contains(id)
                            && !slots.has_ghost_history(id)
                            && counts[id] == 1
                            && scratch_reqs.len() < sc.capacity
                        {
                            let sslot = scratch_reqs.len();
                            scratch_reqs.push((id, sslot));
                            scratch_slot_of_exp[id] = sslot as u32;
                        } else {
                            l1_unique.push(id);
                        }
                    }
                } else {
                    l1_unique.extend_from_slice(&unique_usize);
                }
            } else {
                l1_unique.extend_from_slice(&unique_usize);
            }
            if !scratch_reqs.is_empty() {
                for &(exp, _) in &scratch_reqs {
                    slots.record_ghost_miss(exp);
                }
                self.stats.decode_scratch_bypasses.set(
                    self.stats.decode_scratch_bypasses.get() + scratch_reqs.len() as u64,
                );
            }

            let will_hit_disk = !scratch_reqs.is_empty()
                || l1_unique
                    .iter()
                    .any(|&id| !slots.is_resident(id) && !l2.contains(id));

            let mut z_hit: Option<Array> = None;
            let mut hit_routes_eval: Vec<RouteEntry> = Vec::new();
            let mut step_l2_hits = 0usize;
            let mut step_disk_misses = 0usize;
            let mut scratch_filled = false;
            let mut admitted_this_step: Vec<(usize, usize)> = Vec::new();
            let split = slots.ensure_split_weighted(
                &l1_unique,
                Phase::Decode,
                n_tokens as u64,
                |id| counts[id].max(1) as f64,
                |hit_slots: &[RouteSlot]| {
                    if will_hit_disk && hit_slots.len() < unique_usize.len() {
                        let mut slot_of_exp = [u32::MAX; EXPERTS];
                        for h in hit_slots {
                            slot_of_exp[h.expert] = h.slot as u32;
                        }
                        for (p, &expert) in raw_ids.iter().enumerate() {
                            let s = slot_of_exp[expert as usize];
                            if s != u32::MAX {
                                hit_routes_eval.push(RouteEntry {
                                    orig_pos: p,
                                    tok: (p / top_k) as u32,
                                    slot: s,
                                    expert,
                                });
                            }
                        }
                        if !hit_routes_eval.is_empty() {
                            let t_gpu = Instant::now();
                            let zh = eval_sorted_routes(
                                stream,
                                flat,
                                hidden,
                                w13,
                                w2,
                                &mut hit_routes_eval,
                                false,
                                eval_subset,
                            )?;
                            stream.async_eval(std::slice::from_ref(&zh))?;
                            self.stats.gpu_build_ns.set(
                                self.stats
                                    .gpu_build_ns
                                    .get()
                                    .saturating_add(t_gpu.elapsed().as_nanos() as u64),
                            );
                            z_hit = Some(zh);
                            self.stats
                                .decode_overlaps
                                .set(self.stats.decode_overlaps.get() + 1);
                        }
                    }
                    Ok(())
                },
                |writes| {
                    for w in writes {
                        admitted_this_step.push((w.expert, min_tok[w.expert]));
                    }
                    let sc_pools: &[SlotArray] = self
                        .scratch
                        .as_ref()
                        .map(|s| s.pools.as_slice())
                        .unwrap_or(&[]);
                    let sc_reqs = if !scratch_filled {
                        scratch_filled = true;
                        scratch_reqs.as_slice()
                    } else {
                        &[]
                    };
                    let (h2, dm) = self.fill_layer_and_scratch_with_l2(
                        pools, l2, writes, sc_pools, sc_reqs,
                    )?;
                    step_l2_hits += h2;
                    step_disk_misses += dm;
                    Ok(())
                },
            )?;
            if !scratch_reqs.is_empty() && !scratch_filled {
                let sc_pools = self.scratch.as_ref().unwrap().pools.as_slice();
                let (h2, dm) =
                    self.fill_layer_and_scratch_with_l2(pools, l2, &[], sc_pools, &scratch_reqs)?;
                step_l2_hits += h2;
                step_disk_misses += dm;
            }
            {
                let mut prev = self.last_verify_admitted.borrow_mut();
                prev.clear();
                prev.extend_from_slice(&admitted_this_step);
            }

            self.stats
                .decode_l1_hits
                .set(self.stats.decode_l1_hits.get() + split.hits.len() as u64);
            self.stats
                .decode_l2_hits
                .set(self.stats.decode_l2_hits.get() + step_l2_hits as u64);
            self.stats
                .decode_disk_misses
                .set(self.stats.decode_disk_misses.get() + step_disk_misses as u64);

            if z_hit.is_some() || !scratch_reqs.is_empty() {
                let mut chunks: Vec<Array> = Vec::with_capacity(3);
                let mut inv = vec![0u32; total];
                let mut cursor = 0usize;
                if let Some(zh) = z_hit {
                    for (pos, r) in hit_routes_eval.iter().enumerate() {
                        inv[r.orig_pos] = (cursor + pos) as u32;
                    }
                    cursor += hit_routes_eval.len();
                    chunks.push(zh);
                    // Only L1 misses remain for the L1 pool.
                    let mut miss_slot_of_exp = [u32::MAX; EXPERTS];
                    for m in &split.misses {
                        miss_slot_of_exp[m.expert] = m.slot as u32;
                    }
                    let mut miss_routes = Vec::new();
                    for (p, &expert) in raw_ids.iter().enumerate() {
                        let s = miss_slot_of_exp[expert as usize];
                        if s != u32::MAX {
                            miss_routes.push(RouteEntry {
                                orig_pos: p,
                                tok: (p / top_k) as u32,
                                slot: s,
                                expert,
                            });
                        }
                    }
                    if !miss_routes.is_empty() {
                        let zm = eval_sorted_routes(
                            stream,
                            flat,
                            hidden,
                            w13,
                            w2,
                            &mut miss_routes,
                            false,
                            eval_subset,
                        )?;
                        for (pos, r) in miss_routes.iter().enumerate() {
                            inv[r.orig_pos] = (cursor + pos) as u32;
                        }
                        cursor += miss_routes.len();
                        chunks.push(zm);
                    }
                } else {
                    // No overlapped hit chunk: evaluate all L1 hits + L1 misses together.
                    let mut slot_of_exp = [u32::MAX; EXPERTS];
                    for (&exp, &slot) in l1_unique.iter().zip(split.slots.iter()) {
                        slot_of_exp[exp] = slot as u32;
                    }
                    let mut l1_routes = Vec::with_capacity(total);
                    for (p, &expert) in raw_ids.iter().enumerate() {
                        let s = slot_of_exp[expert as usize];
                        if s != u32::MAX {
                            l1_routes.push(RouteEntry {
                                orig_pos: p,
                                tok: (p / top_k) as u32,
                                slot: s,
                                expert,
                            });
                        }
                    }
                    if !l1_routes.is_empty() {
                        let zl = eval_sorted_routes(
                            stream,
                            flat,
                            hidden,
                            w13,
                            w2,
                            &mut l1_routes,
                            false,
                            eval_subset,
                        )?;
                        for (pos, r) in l1_routes.iter().enumerate() {
                            inv[r.orig_pos] = (cursor + pos) as u32;
                        }
                        cursor += l1_routes.len();
                        chunks.push(zl);
                    }
                }
                if !scratch_reqs.is_empty() {
                    let sc = self.scratch.as_ref().unwrap();
                    let mut sc_routes = Vec::with_capacity(scratch_reqs.len());
                    for (p, &expert) in raw_ids.iter().enumerate() {
                        let s = scratch_slot_of_exp[expert as usize];
                        if s != u32::MAX {
                            sc_routes.push(RouteEntry {
                                orig_pos: p,
                                tok: (p / top_k) as u32,
                                slot: s,
                                expert,
                            });
                        }
                    }
                    if !sc_routes.is_empty() {
                        let zs = eval_sorted_routes(
                            stream,
                            flat,
                            hidden,
                            &sc.w13,
                            &sc.w2,
                            &mut sc_routes,
                            false,
                            eval_subset,
                        )?;
                        for (pos, r) in sc_routes.iter().enumerate() {
                            inv[r.orig_pos] = (cursor + pos) as u32;
                        }
                        chunks.push(zs);
                    }
                }
                let z_all = if chunks.len() == 1 {
                    chunks.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = chunks.iter().collect();
                    Array::concat(&refs, 0)?
                };
                let inv_arr = Array::from_u32(stream, &[total], &inv)?;
                return Ok(StreamedMoeOutput {
                    z: z_all,
                    inv: Some(inv_arr),
                    w2_global_scale,
                    effective_route,
                });
            }

            let mut slot_of_exp = [u32::MAX; EXPERTS];
            for (&exp, &slot) in l1_unique.iter().zip(split.slots.iter()) {
                slot_of_exp[exp] = slot as u32;
            }
            let mut routes: Vec<RouteEntry> = raw_ids
                .iter()
                .enumerate()
                .map(|(p, &expert)| RouteEntry {
                    orig_pos: p,
                    tok: (p / top_k) as u32,
                    slot: slot_of_exp[expert as usize],
                    expert,
                })
                .collect();
            let z = eval_sorted_routes(
                stream,
                flat,
                hidden,
                w13,
                w2,
                &mut routes,
                false,
                eval_subset,
            )?;
            let mut inv = vec![0u32; total];
            for (sorted_pos, r) in routes.iter().enumerate() {
                inv[r.orig_pos] = sorted_pos as u32;
            }
            let inv_arr = Array::from_u32(stream, &[total], &inv)?;
            return Ok(StreamedMoeOutput {
                z,
                inv: Some(inv_arr),
                w2_global_scale,
                effective_route,
            });
        }

        // Prefill cache-preservation policy:
        // 1. Experts already resident in L1 stay in L1 (zero I/O, zero eviction).
        // 2. Non-resident experts fill ONLY currently free L1 slots (warming up
        //    the cache on cold start without evicting sustained hot decode
        //    experts on subsequent turns).
        // 3. Remaining experts hit L2 in host RAM when present (zero disk I/O),
        //    and true disk misses stream through a temporary slot pool while
        //    Metal compute on L1 overlaps the reads.
        let mut in_l1_ids = Vec::with_capacity(unique.len());
        let mut not_in_l1 = Vec::new();
        for &id in &unique {
            if slots.is_resident(id as usize) {
                in_l1_ids.push(id);
            } else {
                not_in_l1.push(id);
            }
        }
        not_in_l1.sort_unstable_by(|&a, &b| {
            counts[b as usize]
                .cmp(&counts[a as usize])
                .then_with(|| l2.contains(b as usize).cmp(&l2.contains(a as usize)))
                .then_with(|| a.cmp(&b))
        });

        let admit_count = not_in_l1.len().min(slots.free_len());
        let (admit_slice, rest_slice) = not_in_l1.split_at(admit_count);
        if !admit_slice.is_empty() {
            let admit_usize: Vec<usize> = admit_slice.iter().map(|&id| id as usize).collect();
            slots.ensure(&admit_usize, Phase::Prefill, |writes| {
                let (_h2, dm) = self.fill_layer_slots_with_l2(pools, l2, writes)?;
                self.stats
                    .prefill_fills
                    .set(self.stats.prefill_fills.get() + dm as u64);
                Ok(())
            })?;
            in_l1_ids.extend_from_slice(admit_slice);
        }

        let mut l1_slot_map = [u32::MAX; EXPERTS];
        for &id in &in_l1_ids {
            if let Some(s) = slots.slot_of(id as usize) {
                l1_slot_map[id as usize] = s as u32;
            }
        }

        // Fast path: every expert needed by this prefill chunk is in L1.
        if rest_slice.is_empty() {
            if total >= 64 {
                let mut routes: Vec<RouteEntry> = raw_ids
                    .iter()
                    .enumerate()
                    .map(|(p, &expert)| RouteEntry {
                        orig_pos: p,
                        tok: (p / top_k) as u32,
                        slot: l1_slot_map[expert as usize],
                        expert,
                    })
                    .collect();
                let z = eval_sorted_routes(
                    stream,
                    flat,
                    hidden,
                    w13,
                    w2,
                    &mut routes,
                    pf,
                    eval_subset,
                )?;
                let mut inv = vec![0u32; total];
                for (sorted_pos, r) in routes.iter().enumerate() {
                    inv[r.orig_pos] = sorted_pos as u32;
                }
                let inv_arr = Array::from_u32(stream, &[total], &inv)?;
                return Ok(StreamedMoeOutput {
                    z,
                    inv: Some(inv_arr),
                    w2_global_scale,
                    effective_route: None,
                });
            } else {
                let mapped: Vec<u32> = raw_ids.iter().map(|&id| l1_slot_map[id as usize]).collect();
                let xe = flat.reshape(&[n_tokens, 1, 1, hidden])?;
                let slot_arr = Array::from_u32(stream, indices.shape(), &mapped)?;
                let z = eval_subset(w13, w2, &xe, &slot_arr, indices, false, false)?;
                return Ok(StreamedMoeOutput {
                    z,
                    inv: None,
                    w2_global_scale,
                    effective_route: None,
                });
            }
        }

        // Split remaining non-L1 experts into L2 RAM hits and true disk misses.
        let mut l2_hit_ids = Vec::new();
        let mut disk_ids_by_freq = Vec::new();
        for &id in rest_slice {
            if l2.contains(id as usize) {
                l2_hit_ids.push(id);
            } else {
                disk_ids_by_freq.push(id);
            }
        }
        // Seed only currently empty L2 slots (cold start) with hottest disk misses.
        let l2_seed_ids: Vec<u32> = disk_ids_by_freq
            .iter()
            .copied()
            .take(l2.free_len())
            .collect();
        let mut disk_ids = disk_ids_by_freq;
        disk_ids.sort_unstable();

        let mut l2_local_map = [u32::MAX; EXPERTS];
        for (local, &id) in l2_hit_ids.iter().enumerate() {
            l2_local_map[id as usize] = local as u32;
        }
        let mut disk_local_map = [u32::MAX; EXPERTS];
        for (local, &id) in disk_ids.iter().enumerate() {
            disk_local_map[id as usize] = local as u32;
        }

        let mut l1_routes = Vec::with_capacity(total);
        let mut l2_routes = Vec::new();
        let mut disk_routes = Vec::new();
        for (p, &expert) in raw_ids.iter().enumerate() {
            let tok = (p / top_k) as u32;
            let s1 = l1_slot_map[expert as usize];
            if s1 != u32::MAX {
                l1_routes.push(RouteEntry {
                    orig_pos: p,
                    tok,
                    slot: s1,
                    expert,
                });
            } else {
                let s2 = l2_local_map[expert as usize];
                if s2 != u32::MAX {
                    l2_routes.push(RouteEntry {
                        orig_pos: p,
                        tok,
                        slot: s2,
                        expert,
                    });
                } else {
                    disk_routes.push(RouteEntry {
                        orig_pos: p,
                        tok,
                        slot: disk_local_map[expert as usize],
                        expert,
                    });
                }
            }
        }

        let mut z_parts: Vec<Array> = Vec::with_capacity(3);
        let mut inv = vec![0u32; total];
        let mut row_offset = 0usize;

        // 1. Launch Metal compute on L1 hits immediately so GPU overlaps L2 copies & disk reads.
        if !l1_routes.is_empty() {
            let z_l1 = eval_sorted_routes(
                stream,
                flat,
                hidden,
                w13,
                w2,
                &mut l1_routes,
                pf,
                eval_subset,
            )?;
            stream.async_eval(std::slice::from_ref(&z_l1))?;
            for (pos, r) in l1_routes.iter().enumerate() {
                inv[r.orig_pos] = (row_offset + pos) as u32;
            }
            row_offset += l1_routes.len();
            z_parts.push(z_l1);
        }

        // 2. Serve L2 hits from host RAM without touching disk or evicting L1.
        if !l2_hit_ids.is_empty() {
            let mut l2_tmp_pools = Vec::with_capacity(self.layer.fields.len());
            for field in &self.layer.fields {
                l2_tmp_pools.push(SlotArray::alloc(
                    stream,
                    l2_hit_ids.len(),
                    &field.shape[1..],
                    field.dtype,
                )?);
            }
            for (local, &id) in l2_hit_ids.iter().enumerate() {
                let ok = l2.copy_into_temp_slot(id as usize, &l2_tmp_pools, local)?;
                if !ok {
                    return Err(Error::Contract("L2 prefill hit disappeared unexpectedly"));
                }
            }
            let l2_arrays = l2_tmp_pools.iter().map(|p| p.array().clone()).collect();
            let (l2_w13, l2_w2) =
                build_projections(self.layer.spec, l2_arrays, self.global.clone())?;
            let z_l2 = eval_sorted_routes(
                stream,
                flat,
                hidden,
                &l2_w13,
                &l2_w2,
                &mut l2_routes,
                pf,
                eval_subset,
            )?;
            stream.async_eval(std::slice::from_ref(&z_l2))?;
            for (pos, r) in l2_routes.iter().enumerate() {
                inv[r.orig_pos] = (row_offset + pos) as u32;
            }
            row_offset += l2_routes.len();
            z_parts.push(z_l2);
        }

        // 3. Stream remaining cold disk misses through a temporary slot pool.
        if !disk_ids.is_empty() {
            self.stats
                .prefill_overflow_reads
                .set(self.stats.prefill_overflow_reads.get() + disk_ids.len() as u64);
            let (ov_pools, ov_w13, ov_w2) = self.read_temp_slot_pools(stream, &disk_ids)?;
            for &id in &l2_seed_ids {
                if !slots.is_resident(id as usize) {
                    let local_slot = disk_local_map[id as usize] as usize;
                    l2.demote_from_pools(&ov_pools, id as usize, local_slot)?;
                    slots.record_prefill_l2(id as usize, counts[id as usize]);
                }
            }
            let z_disk = eval_sorted_routes(
                stream,
                flat,
                hidden,
                &ov_w13,
                &ov_w2,
                &mut disk_routes,
                pf,
                eval_subset,
            )?;
            for (pos, r) in disk_routes.iter().enumerate() {
                inv[r.orig_pos] = (row_offset + pos) as u32;
            }
            z_parts.push(z_disk);
        }

        let z_all = if z_parts.len() == 1 {
            z_parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = z_parts.iter().collect();
            Array::concat(&refs, 0)?
        };
        let inv_arr = Array::from_u32(stream, &[total], &inv)?;
        Ok(StreamedMoeOutput {
            z: z_all,
            inv: Some(inv_arr),
            w2_global_scale,
            effective_route: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_routes_reconstruct_global_order() -> Result<()> {
        let raw = [383, 7, 9, 0, 7, 383, 7, 8, 8, 9, 0];
        let (rows, indices) = remap(&raw)?;
        assert_eq!(rows, [0, 7, 8, 9, 383]);
        let reconstructed: Vec<_> = indices.into_iter().map(|i| rows[i as usize]).collect();
        assert_eq!(reconstructed, raw);
        assert!(remap(&[]).is_err());
        assert!(remap(&[384]).is_err());
        assert!(remap(&[u32::MAX]).is_err());
        Ok(())
    }

    #[test]
    fn dense_prefill_and_single_token_routes_have_the_same_mapping() -> Result<()> {
        let route: Vec<_> = (0..EXPERTS as u32).rev().cycle().take(1024).collect();
        let (rows, ids) = remap(&route)?;
        assert_eq!(rows.len(), EXPERTS);
        for (chunk, mapped) in route.chunks_exact(8).zip(ids.chunks_exact(8)) {
            let (step_rows, step) = remap(chunk)?;
            for (&a, &b) in mapped.iter().zip(&step) {
                assert_eq!(rows[a as usize], step_rows[b as usize]);
            }
        }
        Ok(())
    }

    #[test]
    fn auto_slot_capacities_scale_with_memory_and_allocate_by_entropy() -> Result<()> {
        let resident = 7_178_004_480usize;
        let expert_bytes = 17_915_904usize;
        // 96 GiB M5 Ultra (~77.76 GiB Metal working set, 96 GiB physical RAM)
        let m5_l1 = auto_l1_avg_slots(83_494_174_720, resident, NUM_LAYERS, expert_bytes);
        assert!((68..=74).contains(&m5_l1), "got l1={m5_l1}");
        let m5_l2 = auto_l2_avg_slots(
            103_079_215_104,
            resident,
            m5_l1 * NUM_LAYERS * expert_bytes,
            m5_l1,
            NUM_LAYERS,
            expert_bytes,
        );
        assert!((14..=22).contains(&m5_l2), "got l2={m5_l2}");

        let (l1_caps, l2_caps) = plan_layer_capacities(NUM_LAYERS, m5_l1, m5_l2, false)?;
        assert_eq!(l1_caps.iter().sum::<usize>(), m5_l1 * NUM_LAYERS);
        assert_eq!(l2_caps.iter().sum::<usize>(), m5_l2 * NUM_LAYERS);
        // High-entropy early layer (L3) gets significantly more slots than narrow L42.
        assert!(l1_caps[3] + l2_caps[3] > (l1_caps[42] + l2_caps[42]) * 2);

        // 16 GiB Mac safely falls back to 0 L1 and 0 L2 (uncached direct streaming).
        let m16_l1 = auto_l1_avg_slots(12_884_901_888, resident, NUM_LAYERS, expert_bytes);
        assert_eq!(m16_l1, 0);
        let m16_l2 = auto_l2_avg_slots(17_179_869_184, resident, 0, 0, NUM_LAYERS, expert_bytes);
        assert_eq!(m16_l2, 0);
        Ok(())
    }

    #[test]
    fn l2_victim_cache_tracks_capacity_and_evicts_oldest() {
        let mut l2 = L2VictimCache::new(2, 64);
        assert_eq!(l2.free_len(), 2);
        assert!(!l2.contains(10));

        let b1 = l2.take_buffer_for_insert().unwrap();
        assert_eq!(b1.len(), 64);
        l2.tick += 1;
        l2.entries.insert(10, (l2.tick, b1));
        assert_eq!(l2.free_len(), 1);

        let b2 = l2.take_buffer_for_insert().unwrap();
        l2.tick += 1;
        l2.entries.insert(20, (l2.tick, b2));
        assert_eq!(l2.free_len(), 0);

        // Third insert reuses buffer from oldest entry (10).
        let b3 = l2.take_buffer_for_insert().unwrap();
        assert_eq!(b3.len(), 64);
        assert!(!l2.contains(10));
        assert!(l2.contains(20));
    }

    #[test]
    fn prune_low_weight_misses_keeps_hits_and_renormalizes_mass() {
        let ids = [10, 20, 30, 40, 50, 60, 70, 80];
        let weights = [2.4, 1.8, 1.2, 0.9, 0.6, 0.5, 0.35, 0.25];
        let orig_sum: f32 = weights.iter().sum();
        // Experts 10..60 are RAM hits, 70 (4.4%) and 80 (3.1%) are cold misses.
        let (kept, renorm, pruned) =
            prune_low_weight_misses(&ids, &weights, |id| id <= 60, 0.08).unwrap();
        assert_eq!(pruned, 2);
        assert_eq!(kept, vec![10, 20, 30, 40, 50, 60]);
        let new_sum: f32 = renorm.iter().sum();
        assert!((new_sum - orig_sum).abs() < 1e-4);

        // When all experts are RAM hits, nothing is pruned.
        assert!(prune_low_weight_misses(&ids, &weights, |_| true, 0.20).is_none());
    }
}
