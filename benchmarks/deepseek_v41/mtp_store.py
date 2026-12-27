"""Small, disposable SSD store for the 128-way DSpark stages only."""

from collections import Counter
import os
import shutil
import numpy as np
from expert_io import Bank, RESERVE, ROW_BYTES


class DrafterCache(Bank):
    def __init__(self, r, slots):
        self.env = r
        self.primary = r.bank
        super().__init__(r.root, r.layout, slots, r.fd, r.record, r.pool)

    def read(self, layer, fields, ids):
        self.flush()
        if layer == 0:
            self.heat = Counter({k: v * 0.99 for k, v in self.heat.items() if v > 0.1})
        keys = [(layer, int(i)) for i in ids]
        self.heat.update(keys)
        data = {}
        locations = []
        for key in fields:
            spec = self.layout[key]
            if spec["shape"][0] != 128 or spec["length"] % 128:
                raise ValueError(key)
            data[key] = np.empty(
                (len(ids), *spec["shape"][1:]), self.env.types[spec["dtype"]]
            )
            locations.append(
                (self.opener(spec["file"]), spec["start"], spec["length"] // 128)
            )
        if sum(width for _, _, width in locations) != ROW_BYTES:
            raise ValueError("Unexpected MTP row")
        buffers = [
            [memoryview(array[j]).cast("B") for array in data.values()]
            for j in range(len(keys))
        ]

        def fast(j):
            if (
                os.preadv(self.fd, buffers[j], self.slots[keys[j]] * ROW_BYTES)
                != ROW_BYTES
            ):
                raise EOFError("SSD draft row")

        def slow(item):
            f, j = item
            fd, begin, step = locations[f]
            if os.preadv(fd, [buffers[j][f]], begin + int(ids[j]) * step) != step:
                raise EOFError(fields[f])

        hits = [
            self.reader.submit(fast, j)
            for j, key in enumerate(keys)
            if key in self.slots
        ]
        misses = [j for j, key in enumerate(keys) if key not in self.slots]
        list(
            self.pool.map(slow, ((f, j) for f in range(len(locations)) for j in misses))
        )
        for future in hits:
            future.result()
        self.record("hits", len(hits))
        self.record("ssd_expert_bytes", len(hits) * ROW_BYTES)
        self.record("t7_expert_bytes", len(misses) * ROW_BYTES)
        if self.writes >= 2 * self.capacity:
            return data
        available = self.capacity - len(self.slots)
        if available:
            room = shutil.disk_usage(self.file_root).free - RESERVE
            remaining = self.primary.capacity - len(self.primary.slots)
            available = min(available, room // ROW_BYTES - remaining - 16)
            if available <= 0:
                return data
        victims = iter(
            sorted(set(self.slots).difference(keys), key=lambda k: (self.heat[k], k))
        )
        saves = []
        for j in sorted(misses, key=lambda j: -self.heat[keys[j]]):
            key = keys[j]
            if self.heat[key] < 1.5 or self.writes + len(saves) >= 2 * self.capacity:
                break
            if len(self.slots) + len(saves) < self.capacity:
                if available <= 0:
                    break
                slot = len(self.slots) + len(saves)
                available -= 1
            else:
                victim = next(victims, None)
                if victim is None or self.heat[key] <= self.heat[victim] + 4:
                    break
                slot = self.slots.pop(victim)
            saves.append((key, slot, buffers[j]))
        if saves:
            self.writes += len(saves)
            self.record("write_bytes", len(saves) * ROW_BYTES)
            self.last = self.writer.submit(self._save, saves)
        return data
