//! Persistent 4 KiB-aligned local NVMe L3 expert cache (`F_NOCACHE` DMA).
//!
//! When a large MoE checkpoint resides on a slower external SSD (e.g. USB 3.2
//! Gen 2 at ~0.8 GB/s), every RAM miss pays external bus latency. This module
//! caches fetched experts into a bounded, sparse, 4 KiB-aligned backing file
//! (`experts.l3`) on fast internal NVMe (~13 GB/s):
//! - Every expert record is `record_bytes` (an exact multiple of 4 KiB) with
//!   every tensor field offset also 4 KiB aligned, so `DirectFiles` reads
//!   directly into Metal `SlotArray` unified memory with zero bounce copies and
//!   zero OS page-cache pollution.
//! - New experts read from the source checkpoint are persisted asynchronously
//!   by a single background `F_NOCACHE` writer thread (`sync_channel` bounded to
//!   16 records) so write-through adds zero latency to inference.
//! - An `RwLock`-guarded in-memory index ensures no L3 disk slot is ever
//!   overwritten while a concurrent `pread` is reading it, and `index.bin` is
//!   bound to the checkpoint's SHA-256 metadata fingerprint and updated via
//!   atomic temp-file rename.

use super::checkpoint::Layer;
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, DirectFiles, DirectWriter, FileRows, SlotArray, SlotExtentRead, Stream};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, SyncSender},
        Arc, RwLock,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

const INDEX_MAGIC: &[u8; 8] = b"APXIKL3\x01";
const RESIDENT_MAGIC: &[u8; 8] = b"APXIKR3\x01";
const ALIGN_4K: usize = 4096;
const EMPTY_SLOT: u32 = u32::MAX;
const MAX_PENDING_WRITES: usize = 64;
const FLUSH_INTERVAL_WRITES: u64 = 256;

struct L3Index {
    fingerprint: [u8; 32],
    record_bytes: usize,
    max_slots: usize,
    total_keys: usize,
    next_free_slot: usize,
    tick: u64,
    table: Vec<u32>,
    lru_ticks: Vec<u64>,
    dirty: bool,
}

impl L3Index {
    fn new(
        fingerprint: [u8; 32],
        record_bytes: usize,
        max_slots: usize,
        total_keys: usize,
    ) -> Self {
        Self {
            fingerprint,
            record_bytes,
            max_slots,
            total_keys,
            next_free_slot: 0,
            tick: 0,
            table: vec![EMPTY_SLOT; total_keys],
            lru_ticks: vec![0; total_keys],
            dirty: false,
        }
    }

    fn populated_slots(&self) -> usize {
        self.table.iter().filter(|&&s| s != EMPTY_SLOT).count()
    }

    fn load_if_valid(
        path: &Path,
        fingerprint: [u8; 32],
        record_bytes: usize,
        expected_max_slots: Option<usize>,
        total_keys: usize,
    ) -> Option<Self> {
        let mut f = File::open(path).ok()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?;
        let header_len = 8 + 32 + 8 * 4;
        let expected_len = header_len + total_keys * 4 + total_keys * 8;
        if buf.len() != expected_len || &buf[0..8] != INDEX_MAGIC {
            return None;
        }
        if buf[8..40] != fingerprint {
            return None;
        }
        let read_u64 =
            |off: usize| -> u64 { u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()) };
        let f_rec = read_u64(40) as usize;
        let f_max = read_u64(48) as usize;
        let f_next = read_u64(56) as usize;
        let f_tick = read_u64(64);
        if f_rec != record_bytes
            || f_max == 0
            || f_max > total_keys
            || f_next > f_max
            || expected_max_slots.is_some_and(|m| f_max != m)
        {
            return None;
        }
        let mut table = Vec::with_capacity(total_keys);
        let mut off = header_len;
        for _ in 0..total_keys {
            let s = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            if s != EMPTY_SLOT && (s as usize) >= f_max {
                return None;
            }
            table.push(s);
            off += 4;
        }
        let mut lru_ticks = Vec::with_capacity(total_keys);
        for _ in 0..total_keys {
            lru_ticks.push(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
            off += 8;
        }
        Some(Self {
            fingerprint,
            record_bytes,
            max_slots: f_max,
            total_keys,
            next_free_slot: f_next,
            tick: f_tick,
            table,
            lru_ticks,
            dirty: false,
        })
    }

    fn save_atomic(&mut self, index_path: &Path) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let header_len = 8 + 32 + 8 * 4;
        let mut buf = Vec::with_capacity(header_len + self.total_keys * 12);
        buf.extend_from_slice(INDEX_MAGIC);
        buf.extend_from_slice(&self.fingerprint);
        buf.extend_from_slice(&(self.record_bytes as u64).to_le_bytes());
        buf.extend_from_slice(&(self.max_slots as u64).to_le_bytes());
        buf.extend_from_slice(&(self.next_free_slot as u64).to_le_bytes());
        buf.extend_from_slice(&self.tick.to_le_bytes());
        for &s in &self.table {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        for &t in &self.lru_ticks {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        let tmp_path = index_path.with_extension("bin.tmp");
        let mut file = File::create(&tmp_path)?;
        file.write_all(&buf)?;
        file.sync_data()?;
        drop(file);
        fs::rename(&tmp_path, index_path)?;
        self.dirty = false;
        Ok(())
    }

    /// Claim an exclusive L3 disk slot for `key`. If the cache is full, the
    /// least-recently-used published entry (consulting lock-free `hit_ticks`)
    /// is unpublished first under the write lock (which also waits for any
    /// active reader to finish) before its slot is reused.
    fn claim_slot(&mut self, key: usize, hit_ticks: &[AtomicU64]) -> Option<usize> {
        if self.table[key] != EMPTY_SLOT {
            return None;
        }
        if self.next_free_slot < self.max_slots {
            let slot = self.next_free_slot;
            self.next_free_slot += 1;
            return Some(slot);
        }
        let victim_key = self
            .table
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s != EMPTY_SLOT)
            .min_by_key(|&(k, _)| self.lru_ticks[k].max(hit_ticks[k].load(Ordering::Relaxed)))
            .map(|(k, _)| k)?;
        let slot = self.table[victim_key] as usize;
        self.table[victim_key] = EMPTY_SLOT;
        self.dirty = true;
        Some(slot)
    }

    fn publish_slot(
        &mut self,
        key: usize,
        slot: usize,
        hit_ticks: &[AtomicU64],
        clock: &AtomicU64,
    ) {
        let t = clock.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        self.tick = self.tick.max(t);
        self.table[key] = slot as u32;
        self.lru_ticks[key] = t;
        hit_ticks[key].store(t, Ordering::Relaxed);
        self.dirty = true;
    }

    fn sync_hit_ticks(&mut self, hit_ticks: &[AtomicU64], clock: &AtomicU64) {
        let c = clock.load(Ordering::Relaxed);
        if c > self.tick {
            self.tick = c;
            self.dirty = true;
        }
        for (dst, src) in self.lru_ticks.iter_mut().zip(hit_ticks.iter()) {
            let t = src.load(Ordering::Relaxed);
            if t > *dst {
                *dst = t;
                self.dirty = true;
            }
        }
    }
}

struct WriteJob {
    key: usize,
    data: Vec<u8>,
}

/// Compute a stable SHA-256 fingerprint of a checkpoint's shard metadata so
/// `experts.l3` is automatically invalidated if the checkpoint changes.
pub(super) fn checkpoint_fingerprint(
    shard_paths: &[PathBuf],
    resident_bytes: usize,
    expert_bytes: usize,
    record_bytes: usize,
) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    hasher.update(INDEX_MAGIC);
    hasher.update((shard_paths.len() as u64).to_le_bytes());
    hasher.update((resident_bytes as u64).to_le_bytes());
    hasher.update((expert_bytes as u64).to_le_bytes());
    hasher.update((record_bytes as u64).to_le_bytes());
    for path in shard_paths {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let len = path.metadata()?.len();
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update(len.to_le_bytes());
    }
    Ok(hasher.finalize().into())
}

fn align_up_4k(n: usize) -> usize {
    (n + ALIGN_4K - 1) & !(ALIGN_4K - 1)
}

/// Load resident dense text tensors from a 4 KiB-aligned NVMe cache file
/// (`resident.l3`) when valid for `fingerprint`; otherwise load from `source`
/// shards and persist `resident.l3` for fast subsequent cold starts (~0.6 s vs ~9.3 s).
pub(super) fn load_or_cache_resident(
    stream: &Stream,
    dir: &Path,
    fingerprint: [u8; 32],
    resident: &[(String, FileRows)],
    source: &DirectFiles,
    io_lanes: usize,
) -> Result<HashMap<String, Array>> {
    fs::create_dir_all(dir)?;
    let data_path = dir.join("resident.l3");
    let meta_path = dir.join("resident.idx");

    // Compute deterministic 4 KiB-aligned layout for all resident tensors.
    let mut offsets = Vec::with_capacity(resident.len());
    let mut sizes = Vec::with_capacity(resident.len());
    let mut cursor = 0usize;
    for (_, t) in resident {
        let nbytes = t.shape.iter().copied().product::<usize>() * t.dtype.size_in_bytes();
        offsets.push(cursor);
        sizes.push(nbytes);
        cursor = cursor
            .checked_add(align_up_4k(nbytes.max(1)))
            .ok_or(Error::Contract("resident L3 cache size overflow"))?;
    }
    let total_bytes = cursor;

    // Validate existing `resident.idx` + `resident.l3`.
    let valid = (|| -> Option<()> {
        let mut f = File::open(&meta_path).ok()?;
        let mut hdr = [0u8; 8 + 32 + 16];
        f.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != RESIDENT_MAGIC || hdr[8..40] != fingerprint {
            return None;
        }
        let count = u64::from_le_bytes(hdr[40..48].try_into().unwrap()) as usize;
        let bytes = u64::from_le_bytes(hdr[48..56].try_into().unwrap()) as usize;
        if count != resident.len() || bytes != total_bytes {
            return None;
        }
        let m = data_path.metadata().ok()?;
        if m.len() as usize != total_bytes {
            return None;
        }
        Some(())
    })()
    .is_some();

    if valid {
        let l3_reader =
            DirectFiles::open_with_cache(stream, std::slice::from_ref(&data_path), true)?;
        let mut fixed = HashMap::with_capacity(resident.len());
        let mut i = 0usize;
        while i < resident.len() {
            let end = (i + 64).min(resident.len());
            let mut fields = Vec::with_capacity(end - i);
            for j in i..end {
                let mut shape = Vec::with_capacity(1 + resident[j].1.shape.len());
                shape.push(1);
                shape.extend_from_slice(&resident[j].1.shape);
                fields.push(FileRows {
                    file: 0,
                    offset: offsets[j],
                    shape,
                    dtype: resident[j].1.dtype,
                });
            }
            let arrays = l3_reader.read_rows(&fields, &[0], io_lanes)?;
            for ((name, t), array) in resident[i..end].iter().zip(arrays) {
                fixed.insert(name.clone(), array.reshape(&t.shape)?);
            }
            i = end;
        }
        return Ok(fixed);
    }

    // Cache miss: load from source shards as SlotArrays so we can write
    // `resident.l3` sequentially via F_NOCACHE without re-reading from GPU.
    let writer = DirectWriter::open(&data_path, total_bytes)?;
    let mut fixed = HashMap::with_capacity(resident.len());
    let mut pad_buf = Vec::new();
    let mut i = 0usize;
    while i < resident.len() {
        let end = (i + 64).min(resident.len());
        let mut fields = Vec::with_capacity(end - i);
        for (_, t) in &resident[i..end] {
            let mut field = t.clone();
            field.shape.insert(0, 1);
            fields.push(field);
        }
        let slots = source.read_rows_as_slots(&fields, &[0], io_lanes)?;
        for (j, ((name, t), slot_arr)) in (i..end).zip(resident[i..end].iter().zip(slots)) {
            let raw = slot_arr.as_bytes();
            let aligned_len = align_up_4k(sizes[j].max(1));
            if raw.len() == aligned_len {
                writer.pwrite_at(offsets[j], raw)?;
            } else {
                pad_buf.clear();
                pad_buf.resize(aligned_len, 0);
                pad_buf[..raw.len()].copy_from_slice(raw);
                writer.pwrite_at(offsets[j], &pad_buf)?;
            }
            fixed.insert(name.clone(), slot_arr.array().reshape(&t.shape)?);
        }
        i = end;
    }
    drop(writer);

    let mut hdr = Vec::with_capacity(8 + 32 + 16);
    hdr.extend_from_slice(RESIDENT_MAGIC);
    hdr.extend_from_slice(&fingerprint);
    hdr.extend_from_slice(&(resident.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(total_bytes as u64).to_le_bytes());
    let tmp = meta_path.with_extension("idx.tmp");
    let mut f = File::create(&tmp)?;
    f.write_all(&hdr)?;
    f.sync_data()?;
    drop(f);
    fs::rename(&tmp, &meta_path)?;
    Ok(fixed)
}

pub(super) struct L3NvmeCache {
    index_path: PathBuf,
    record_bytes: usize,
    experts_per_layer: usize,
    max_slots: usize,
    fully_packed: bool,
    reader: DirectFiles,
    index: Arc<RwLock<L3Index>>,
    hit_ticks: Arc<Vec<AtomicU64>>,
    clock: Arc<AtomicU64>,
    tx: Option<SyncSender<WriteJob>>,
    worker: Option<JoinHandle<()>>,
    writes_completed: Arc<AtomicU64>,
    writes_dropped: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Drop for L3NvmeCache {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if !self.fully_packed {
            if let Ok(mut idx) = self.index.write() {
                idx.sync_hit_ticks(&self.hit_ticks, &self.clock);
                let _ = idx.save_atomic(&self.index_path);
            }
        }
    }
}

impl L3NvmeCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        stream: &Stream,
        dir: &Path,
        explicit_cache_gb: Option<usize>,
        default_cache_gb: usize,
        record_bytes: usize,
        fingerprint: [u8; 32],
        num_layers: usize,
        experts_per_layer: usize,
    ) -> Result<Self> {
        let cache_gb = explicit_cache_gb.unwrap_or(default_cache_gb);
        if record_bytes == 0 || !record_bytes.is_multiple_of(ALIGN_4K) || cache_gb == 0 {
            return Err(Error::Contract(
                "L3 NVMe cache requires 4 KiB-aligned expert records and non-zero size",
            ));
        }
        let total_keys = num_layers
            .checked_mul(experts_per_layer)
            .ok_or(Error::Contract("L3 key count overflow"))?;
        let budget_bytes = cache_gb
            .checked_mul(1024 * 1024 * 1024)
            .ok_or(Error::Contract("L3 cache byte budget overflow"))?;
        let default_max_slots = (budget_bytes / record_bytes).min(total_keys);
        if default_max_slots == 0 {
            return Err(Error::Contract("L3 NVMe cache too small for one expert"));
        }

        fs::create_dir_all(dir)?;
        let data_path = dir.join("experts.l3");
        let index_path = dir.join("index.bin");

        let expected_max = explicit_cache_gb.map(|_| default_max_slots);
        let index_state = L3Index::load_if_valid(
            &index_path,
            fingerprint,
            record_bytes,
            expected_max,
            total_keys,
        )
        .filter(|idx| {
            idx.max_slots
                .checked_mul(record_bytes)
                .is_some_and(|cap| data_path.metadata().is_ok_and(|m| m.len() as usize == cap))
        })
        .unwrap_or_else(|| L3Index::new(fingerprint, record_bytes, default_max_slots, total_keys));

        let max_slots = index_state.max_slots;
        let capacity_bytes = max_slots
            .checked_mul(record_bytes)
            .ok_or(Error::Contract("L3 backing file size overflow"))?;
        let fully_packed = index_state.populated_slots() == total_keys;

        let hit_ticks: Arc<Vec<AtomicU64>> = Arc::new(
            index_state
                .lru_ticks
                .iter()
                .map(|&t| AtomicU64::new(t))
                .collect(),
        );
        let clock = Arc::new(AtomicU64::new(index_state.tick));
        let index = Arc::new(RwLock::new(index_state));
        let writes_completed = Arc::new(AtomicU64::new(0));

        let (reader, tx, worker) = if fully_packed {
            let reader =
                DirectFiles::open_with_cache(stream, std::slice::from_ref(&data_path), true)?;
            (reader, None, None)
        } else {
            let writer = DirectWriter::open(&data_path, capacity_bytes)?;
            let reader =
                DirectFiles::open_with_cache(stream, std::slice::from_ref(&data_path), true)?;
            let (tx, rx) = mpsc::sync_channel::<WriteJob>(MAX_PENDING_WRITES);

            let worker_index = Arc::clone(&index);
            let worker_ticks = Arc::clone(&hit_ticks);
            let worker_clock = Arc::clone(&clock);
            let worker_done = Arc::clone(&writes_completed);
            let worker_index_path = index_path.clone();
            let worker = thread::Builder::new()
                .name("inkling2-l3-nvme-writer".into())
                .spawn(move || {
                    let mut since_flush = 0u64;
                    while let Ok(job) = rx.recv() {
                        if job.data.len() != record_bytes {
                            continue;
                        }
                        let slot = {
                            let Ok(mut idx) = worker_index.write() else {
                                break;
                            };
                            idx.claim_slot(job.key, &worker_ticks)
                        };
                        let Some(slot) = slot else {
                            continue;
                        };
                        let offset = slot * record_bytes;
                        if writer.pwrite_at(offset, &job.data).is_ok() {
                            if let Ok(mut idx) = worker_index.write() {
                                idx.publish_slot(job.key, slot, &worker_ticks, &worker_clock);
                                since_flush += 1;
                                if since_flush >= FLUSH_INTERVAL_WRITES {
                                    idx.sync_hit_ticks(&worker_ticks, &worker_clock);
                                    let _ = idx.save_atomic(&worker_index_path);
                                    since_flush = 0;
                                }
                            }
                            worker_done.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if let Ok(mut idx) = worker_index.write() {
                        idx.sync_hit_ticks(&worker_ticks, &worker_clock);
                        let _ = idx.save_atomic(&worker_index_path);
                    }
                })
                .map_err(|e| Error::Other(format!("spawn L3 NVMe writer thread: {e}")))?;
            (reader, Some(tx), Some(worker))
        };

        Ok(Self {
            index_path,
            record_bytes,
            experts_per_layer,
            max_slots,
            fully_packed,
            reader,
            index,
            hit_ticks,
            clock,
            tx,
            worker,
            writes_completed,
            writes_dropped: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    /// Sequentially pack all missing experts from `source` shards into
    /// `experts.l3` + `index.bin` using `F_NOCACHE` direct I/O (bounded RAM,
    /// resumable per layer). Returns `(populated_slots, total_keys)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_all_from_source(
        dir: &Path,
        cache_gb: usize,
        record_bytes: usize,
        fingerprint: [u8; 32],
        layers: &[Layer],
        experts_per_layer: usize,
        source: &DirectFiles,
        io_lanes: usize,
    ) -> Result<(usize, usize)> {
        if record_bytes == 0 || !record_bytes.is_multiple_of(ALIGN_4K) || cache_gb == 0 {
            return Err(Error::Contract(
                "L3 NVMe pack requires 4 KiB-aligned expert records and non-zero budget",
            ));
        }
        let total_keys = layers
            .len()
            .checked_mul(experts_per_layer)
            .ok_or(Error::Contract("L3 key count overflow"))?;
        let budget_bytes = cache_gb
            .checked_mul(1024 * 1024 * 1024)
            .ok_or(Error::Contract("L3 cache byte budget overflow"))?;
        let max_slots = (budget_bytes / record_bytes).min(total_keys);
        if max_slots < total_keys {
            return Err(Error::Contract(
                "APXINF_INKLING2_NVME_CACHE_GB is too small to hold all checkpoint experts (need >= 310 GiB)",
            ));
        }
        let capacity_bytes = max_slots
            .checked_mul(record_bytes)
            .ok_or(Error::Contract("L3 backing file size overflow"))?;

        fs::create_dir_all(dir)?;
        let data_path = dir.join("experts.l3");
        let index_path = dir.join("index.bin");

        let mut idx = L3Index::load_if_valid(
            &index_path,
            fingerprint,
            record_bytes,
            Some(max_slots),
            total_keys,
        )
        .filter(|_| {
            data_path
                .metadata()
                .is_ok_and(|m| m.len() as usize == capacity_bytes)
        })
        .unwrap_or_else(|| L3Index::new(fingerprint, record_bytes, max_slots, total_keys));

        if idx.populated_slots() == total_keys {
            return Ok((total_keys, total_keys));
        }

        let writer = DirectWriter::open(&data_path, capacity_bytes)?;
        let ticks: Vec<AtomicU64> = idx.lru_ticks.iter().map(|&t| AtomicU64::new(t)).collect();
        let clock = AtomicU64::new(idx.tick);
        let mut record_buf = vec![0u8; record_bytes];
        let t_start = Instant::now();
        let mut newly_written = 0usize;

        for (layer_idx, layer) in layers.iter().enumerate() {
            let base_key = layer_idx * experts_per_layer;
            let missing: Vec<u32> = (0..experts_per_layer)
                .filter(|&e| idx.table[base_key + e] == EMPTY_SLOT)
                .map(|e| e as u32)
                .collect();
            if missing.is_empty() {
                continue;
            }
            // Read 32 experts (~573 MiB) per batch to stay sequential on USB
            // while keeping host RAM usage under ~1.5 GiB.
            for batch in missing.chunks(32) {
                let pools = source.read_rows_as_slots(&layer.fields, batch, io_lanes)?;
                for (local, &exp_id) in batch.iter().enumerate() {
                    let key = base_key + exp_id as usize;
                    let mut off = 0usize;
                    for pool in &pools {
                        let stride = pool.row_stride();
                        pool.read_slot_into(local, &mut record_buf[off..off + stride])?;
                        off += stride;
                    }
                    if let Some(slot) = idx.claim_slot(key, &ticks) {
                        writer.pwrite_at(slot * record_bytes, &record_buf)?;
                        idx.publish_slot(key, slot, &ticks, &clock);
                        newly_written += 1;
                    }
                }
            }
            idx.sync_hit_ticks(&ticks, &clock);
            idx.save_atomic(&index_path)?;
            let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
            let gib_s =
                (newly_written as f64 * record_bytes as f64) / (1024.0 * 1024.0 * 1024.0) / elapsed;
            eprintln!(
                "pack-l3: layer {}/{} done ({}/{} experts, {:.2} GiB/s)",
                layer_idx + 1,
                layers.len(),
                idx.populated_slots(),
                total_keys,
                gib_s
            );
        }
        Ok((idx.populated_slots(), total_keys))
    }

    pub(super) fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub(super) fn populated_slots(&self) -> usize {
        self.index
            .read()
            .map(|idx| idx.populated_slots())
            .unwrap_or(0)
    }

    pub(super) fn stats_snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.writes_completed.load(Ordering::Relaxed),
            self.writes_dropped.load(Ordering::Relaxed),
        )
    }

    /// Read any L3-resident experts from `requests = &[(expert_id, target_slot)]`
    /// directly into `pools` via 4 KiB-aligned zero-copy `F_NOCACHE` `pread`.
    /// Returns a parallel `Vec<bool>` marking which requests hit L3.
    pub(super) fn fill_hits(
        &self,
        layer_idx: usize,
        pools: &[SlotArray],
        requests: &[(usize, usize)],
        lanes: usize,
    ) -> Result<Vec<bool>> {
        self.fill_hits_dual(layer_idx, pools, requests, &[], &[], lanes)
            .map(|(a, _)| a)
    }

    /// Read L3-resident experts into two disjoint destination pool sets (e.g.,
    /// per-layer L1 `pools_a` and shared zero-pollution scratch `pools_b`) in
    /// ONE single parallel `F_NOCACHE` `fill_slot_extents` batch.
    pub(super) fn fill_hits_dual(
        &self,
        layer_idx: usize,
        pools_a: &[SlotArray],
        reqs_a: &[(usize, usize)],
        pools_b: &[SlotArray],
        reqs_b: &[(usize, usize)],
        lanes: usize,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        if reqs_a.is_empty() && reqs_b.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let guard = self
            .index
            .read()
            .map_err(|_| Error::Other("L3 NVMe index lock poisoned".into()))?;
        let mut flags_a = vec![false; reqs_a.len()];
        let mut flags_b = vec![false; reqs_b.len()];
        let mut extents = Vec::with_capacity(
            reqs_a.len() * pools_a.len() + reqs_b.len() * pools_b.len(),
        );
        let mut l3_hits = 0u64;
        let mut l3_misses = 0u64;
        let base_key = layer_idx * self.experts_per_layer;

        for (pools, reqs, flags) in [
            (pools_a, reqs_a, flags_a.as_mut_slice()),
            (pools_b, reqs_b, flags_b.as_mut_slice()),
        ] {
            for (i, &(expert, target_slot)) in reqs.iter().enumerate() {
                let key = base_key + expert;
                let slot = guard.table[key];
                if slot != EMPTY_SLOT {
                    flags[i] = true;
                    l3_hits += 1;
                    if !self.fully_packed {
                        let t = self.clock.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                        self.hit_ticks[key].store(t, Ordering::Relaxed);
                    }
                    let mut offset = (slot as usize) * self.record_bytes;
                    for pool in pools {
                        extents.push(SlotExtentRead {
                            file: 0,
                            source_offset: offset,
                            target: pool,
                            target_slot,
                        });
                        offset += pool.row_stride();
                    }
                } else {
                    l3_misses += 1;
                }
            }
        }

        if !extents.is_empty() {
            self.reader.fill_slot_extents(&extents, lanes)?;
        }
        drop(guard);
        self.hits.fetch_add(l3_hits, Ordering::Relaxed);
        self.misses.fetch_add(l3_misses, Ordering::Relaxed);
        Ok((flags_a, flags_b))
    }

    /// Asynchronously persist a freshly fetched expert from `pools` at
    /// `source_slot` into L3 NVMe. Non-blocking: drops the write if the bounded
    /// queue is full so inference never stalls.
    pub(super) fn enqueue_from_pools(
        &self,
        layer_idx: usize,
        expert: usize,
        pools: &[SlotArray],
        source_slot: usize,
    ) -> Result<()> {
        let key = layer_idx * self.experts_per_layer + expert;
        if let Ok(guard) = self.index.read() {
            if guard.table[key] != EMPTY_SLOT {
                return Ok(());
            }
        }
        let Some(tx) = &self.tx else {
            return Ok(());
        };
        let mut data = vec![0u8; self.record_bytes];
        let mut offset = 0usize;
        for pool in pools {
            let stride = pool.row_stride();
            pool.read_slot_into(source_slot, &mut data[offset..offset + stride])?;
            offset += stride;
        }
        if tx.try_send(WriteJob { key, data }).is_err() {
            self.writes_dropped.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l3_index_roundtrips_and_rejects_mismatched_fingerprint() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("index.bin");
        let fp = [0x42u8; 32];
        let mut idx = L3Index::new(fp, 4096, 4, 16);
        let ticks: Vec<AtomicU64> = (0..16).map(|_| AtomicU64::new(0)).collect();
        let clock = AtomicU64::new(0);
        let s0 = idx.claim_slot(3, &ticks).unwrap();
        idx.publish_slot(3, s0, &ticks, &clock);
        let s1 = idx.claim_slot(7, &ticks).unwrap();
        idx.publish_slot(7, s1, &ticks, &clock);
        idx.save_atomic(&path)?;

        let loaded = L3Index::load_if_valid(&path, fp, 4096, Some(4), 16).unwrap();
        assert_eq!(loaded.table[3], s0 as u32);
        assert_eq!(loaded.table[7], s1 as u32);
        assert_eq!(loaded.populated_slots(), 2);
        // Auto-adopt existing max_slots when caller omits explicit cache budget.
        let auto = L3Index::load_if_valid(&path, fp, 4096, None, 16).unwrap();
        assert_eq!(auto.max_slots, 4);

        // Mismatched fingerprint or geometry invalidates the index cleanly.
        assert!(L3Index::load_if_valid(&path, [0x99u8; 32], 4096, Some(4), 16).is_none());
        assert!(L3Index::load_if_valid(&path, fp, 8192, Some(4), 16).is_none());
        assert!(L3Index::load_if_valid(&path, fp, 4096, Some(8), 16).is_none());
        Ok(())
    }

    #[test]
    fn l3_index_lru_touch_protects_hot_key_from_eviction() {
        let mut idx = L3Index::new([1u8; 32], 4096, 2, 8);
        let ticks: Vec<AtomicU64> = (0..8).map(|_| AtomicU64::new(0)).collect();
        let clock = AtomicU64::new(0);
        let s0 = idx.claim_slot(1, &ticks).unwrap();
        idx.publish_slot(1, s0, &ticks, &clock);
        let s1 = idx.claim_slot(2, &ticks).unwrap();
        idx.publish_slot(2, s1, &ticks, &clock);
        // Simulate a read hit on older key 1 -> bumps its LRU tick past key 2.
        let t_hit = clock.fetch_add(1, Ordering::Relaxed) + 1;
        ticks[1].store(t_hit, Ordering::Relaxed);
        // Full -> must evict untouched key 2 (s1), keeping hot key 1 (s0).
        let s2 = idx.claim_slot(5, &ticks).unwrap();
        assert_eq!(s2, s1);
        assert_eq!(idx.table[2], EMPTY_SLOT);
        assert_eq!(idx.table[1], s0 as u32);
        idx.publish_slot(5, s2, &ticks, &clock);
        assert_eq!(idx.table[5], s1 as u32);
        assert_eq!(idx.table[1], s0 as u32);
    }
}
