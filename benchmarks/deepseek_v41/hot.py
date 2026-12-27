"""Use a bounded in-memory tier and speculative local reads one layer ahead."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from collections import Counter
import shutil

import numpy as np

from expert_io import Bank, RESERVE
from scales import MATRIX, WEIGHTS, PAGE, space
from locality import History
from residency import Pinned


def pages_in_core(array):
    # Inspect only this process's aligned, contiguous resident cache.
    if array.ctypes.data % PAGE or array.nbytes % PAGE or not array.flags.c_contiguous:
        raise ValueError("Invalid cache slab")
    pages = array.nbytes // PAGE
    status = np.empty(pages, np.uint8)
    mincore = ct.CDLL(None).mincore
    mincore.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
    mincore.restype = ct.c_int
    if mincore(array.ctypes.data, array.nbytes, status.ctypes.data):
        raise OSError("mincore")
    return int((status & 1).sum())


class HotBank(Bank):
    ahead = 3
    threshold = 0.70

    def __init__(self, *args, rows):
        super().__init__(*args)
        self.rows = rows
        self.history = History(self.rows, self.ahead, self.threshold)
        self.in_ram = {}
        self.available = list(range(self.rows))
        self.slab = None
        self.pinned = None
        self.pending = {}
        self.prefetcher = ThreadPoolExecutor(2)

    def close(self):
        self.prefetcher.shutdown()
        self.pending.clear()
        self.in_ram.clear()
        self.slab = None
        try:
            if self.pinned is not None:
                self.pinned.release()
        finally:
            super().close()

    def begin(self):
        if self.pending:
            raise RuntimeError("Prefetch passed a block boundary")
        self.history.begin(self.in_ram)
        for key in list(self.in_ram):
            if key not in self.history.eligible:
                self.available.append(self.in_ram.pop(key))
        if self.slab is None and self.history.eligible:
            self.pinned = Pinned(self.rows)
            self.slab = self.pinned.data
        if self.slab is not None and self.history.steps % 8 == 0:
            self.record("cache_resident_pages", pages_in_core(self.slab))
            self.record("cache_total_pages", self.slab.nbytes // PAGE)

    def stage(self, layer):
        # The history has no records from future verification calls.
        # Pending writes cannot touch an already assigned slot.
        for key in self.history.predict(layer, self.slots, self.in_ram):
            slot = self.slots[key]
            self.pending[key] = (slot, self.prefetcher.submit(self.read_ahead, slot))
        return len(self.pending)

    def cache(self, keys, cells):
        self.history.observed(keys)
        writes = 0
        for j, k in enumerate(keys):
            if k in self.history.eligible and k not in self.in_ram:
                slot = self.available.pop()
                for col, src in enumerate(cells[j]):
                    memoryview(self.slab[slot, col])[:] = src
                self.in_ram[k] = slot
                writes += 1
        self.record("ram_insert", writes)
        if len(self.in_ram) + len(self.available) != self.rows:
            raise RuntimeError("Overlapping cache lines")

    def store(self, keys, indices, cells):
        self.flush()
        if (
            len(self.slots) < self.capacity
            and shutil.disk_usage(self.file_root).free < RESERVE + 16 * WEIGHTS
        ):
            self.capacity = self.planner.capacity = len(self.slots)
        layer = keys[0][0]
        counts = Counter((layer, int(x)) for x in indices)
        jobs = self.planner.decide(keys, counts, self.slots)
        if jobs:
            writes = [(key, slot, cells[keys.index(key)]) for key, slot in jobs]
            self.record("write_bytes", len(writes) * self.stride)
            self.last = self.writer.submit(self._save, writes)

    def allocate(self, layer, n):
        data = {}
        source = []
        arrays = []
        for name, w, s in self.specs[layer]:
            value = space(n * MATRIX).view(np.uint32).reshape(n, *w["shape"][1:])
            data[name + ".weight"] = value
            arrays.append(value)
            source.append((self.opener(w["file"]), w["start"]))
        cells = [[memoryview(x[j]).cast("B") for x in arrays] for j in range(n)]
        return data, source, cells
