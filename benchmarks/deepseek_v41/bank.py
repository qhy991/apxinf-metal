"""Keep the target precision independent of cache state, including prefill."""

import os
import threading
from time import perf_counter
import numpy as np
import shutil
from concurrent.futures import ThreadPoolExecutor
from admission import Planner
from codec import Pairs
from expert_io import RESERVE, ROW_BYTES
from hot import HotBank
from scales import BLOCK, MATRIX, PROJECTIONS, SCALE, Sidecar, WEIGHTS, space


class PairBank(HotBank):
    verifying = False

    def __init__(self, runtime, bits, low_memory, *, hot_rows=64):
        if bits not in ("3", "3.5", "4"):
            raise ValueError("Unsupported matrix width")
        self.pair_bits = int(float(bits) * 2)
        self.codec = None if bits == "4" else Pairs(self.pair_bits)
        self.stride = self.codec.stride if self.codec else WEIGHTS
        self.scratch = threading.local()
        self.specs = {}
        for layer in range(40):
            prefix = f"language_model.layers.{layer}.ffn.experts."
            self.specs[layer] = []
            for col in PROJECTIONS:
                name = prefix + col
                w = runtime.layout[name + ".weight"]
                s = runtime.layout[name + ".scales"]
                if (
                    w["dtype"] != "U32"
                    or s["dtype"] != "U8"
                    or w["length"] != 384 * MATRIX
                    or s["length"] != 384 * SCALE
                    or w["shape"][0] != 384
                    or s["shape"][0] != 384
                ):
                    raise ValueError(name)
                self.specs[layer].append((name, w, s))
        super().__init__(
            runtime.root,
            runtime.layout,
            0,
            runtime.fd,
            runtime.record,
            runtime.pool,
            rows=0 if low_memory else hot_rows,
        )
        available = (
            shutil.disk_usage(runtime.root).free - RESERVE - 96 * ROW_BYTES - (1 << 30)
        )
        limit = 2720 if low_memory else 2944
        budget = min(limit, max(0, available // WEIGHTS)) * WEIGHTS
        self.capacity = budget // self.stride
        self.planner = Planner(self.capacity)
        self.side = Sidecar()
        self.unpack = ThreadPoolExecutor(2)

    def close(self):
        try:
            super().close()
        finally:
            self.unpack.shutdown()
            self.side.close()

    def tile(self):
        if not hasattr(self.scratch, "tile"):
            self.scratch.tile = space(self.codec.stride).reshape(3, self.codec.size)
        return self.scratch.tile

    def _save(self, items):
        tile = self.tile() if self.codec else None
        saved = []
        for key, slot, views in items:
            if self.codec:
                for col in range(3):
                    self.codec.pack(col, views[col], tile[col])
                written = os.pwrite(self.fd, tile, slot * self.stride)
            else:
                written = os.pwritev(self.fd, views, slot * self.stride)
            if written != self.stride:
                raise IOError("Short compact matrix write")
            saved.append((key, slot))
        return saved

    def read_word(self, slot, views):
        if self.codec is None:
            if os.preadv(self.fd, views, slot * self.stride) != self.stride:
                raise EOFError("Short reference matrix read")
            return
        tile = self.tile()
        if os.preadv(self.fd, [tile], slot * self.codec.stride) != self.codec.stride:
            raise EOFError("Short compact matrix read")
        for col in range(3):
            self.codec.expand(col, tile[col], views[col])

    def read_ahead(self, slot):
        target = space(WEIGHTS).reshape(3, MATRIX)
        self.read_word(slot, target)
        return target, perf_counter()

    def fetch(self, layer, fields, ids, indices):
        t0 = perf_counter()
        if layer == 0:
            self.flush()
            self.planner.tick(self.verifying, self.slots)
            if self.verifying:
                self.begin()
        keys = [(layer, int(i)) for i in ids]
        n = len(keys)
        if not n or n != len(set(keys)) or any(i < 0 or i >= 384 for _, i in keys):
            raise ValueError("Bad expert selection")
        data, sources, cells = self.allocate(layer, n)
        scales = space(n * BLOCK).reshape(n, 3, SCALE)
        local = []
        copies = []
        absent = []
        for j, key in enumerate(keys):
            if key in self.in_ram or key in self.pending:
                copies.append((j, key))
            elif key in self.slots:
                local.append(
                    self.reader.submit(self.read_word, self.slots[key], cells[j])
                )
            else:
                absent.append(j)

        def read_source(j, col):
            fd, offset = sources[col]
            dest = cells[j][col]
            if os.preadv(fd, [dest], offset + MATRIX * keys[j][1]) != MATRIX:
                raise EOFError("Incomplete checkpoint matrix")
            if self.codec:
                self.codec.recode(col, dest)

        from_t7 = [
            self.pool.submit(read_source, j, col) for col in range(3) for j in absent
        ]
        jobs = [
            self.unpack.submit(self.side.read, layer, k[1], scales[j])
            for j, k in enumerate(keys)
        ]
        hits = ready = 0
        for j, key in copies:
            if key in self.in_ram:
                planes = self.slab[self.in_ram[key]]
            else:
                slot, job = self.pending[key]
                if self.slots.get(key) != slot:
                    raise RuntimeError("Changed slot during prefetch")
                planes, when = job.result()
                ready += int(when <= t0)
                hits += 1
            for col in range(3):
                cells[j][col][:] = memoryview(planes[col])
        waste = len(self.pending) - hits
        for slot, job in self.pending.values():
            job.result()
        self.pending.clear()
        for job in from_t7:
            job.result()
        joined = perf_counter()
        for job in local:
            job.result()
        complete = perf_counter()
        scale_bytes = sum(job.result() for job in jobs)
        for col, (name, _, spec) in enumerate(self.specs[layer]):
            data[name + ".scales"] = np.ascontiguousarray(scales[:, col]).reshape(
                n, *spec["shape"][1:]
            )
        if set(fields) != data.keys():
            raise ValueError("Mismatch in routed fields")
        built = perf_counter()
        if self.verifying:
            self.cache(keys, cells)
        end = perf_counter()
        self.store(keys, indices, cells)
        ahead = self.stage(layer + 1) if self.verifying else 0
        for tag, value in dict(
            pair_layers=1,
            pair_bits_sum=self.pair_bits,
            pair_rows=n,
            pair_misses=len(absent),
            pair_recode=len(absent) if self.codec else 0,
            pair_direct=len(local),
            pair_ram=len(copies) - hits,
            hits=n - len(absent),
            ram_hits=len(copies) - hits,
            ram_fill_s=end - built,
            prefetch_issued=ahead,
            prefetch_use=hits,
            prefetch_ready=ready,
            prefetch_waste=waste,
            t7_matrix_reads=3 * len(absent),
            t7_expert_bytes=len(absent) * WEIGHTS,
            ssd_expert_bytes=(len(local) + ahead) * self.stride + scale_bytes,
            scale_bytes=scale_bytes,
            expert_s=end - t0,
            external_join_s=joined - t0,
            nvme_tail_s=complete - joined,
            scales_tail_s=built - complete,
        ).items():
            self.record(tag, value)
        return data
