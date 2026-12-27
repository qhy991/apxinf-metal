"""Check the disk layout and text-agnostic replacement policy."""

import unittest
import zlib
import tempfile
import os
import ctypes as ct

import numpy as np

import scales
from admission import Planner


class ScaleTests(unittest.TestCase):
    def test_tile_widths_and_bases(self):
        raw = bytes(
            [252, 253, 254, 255] * 512
            + [100, 102, 113, 115] * 512
            + [0, 1, 254, 255] * 512
        )
        target = ct.create_string_buffer(8192)
        restored = ct.create_string_buffer(len(raw))
        size = scales.lib.pack_scales(raw, len(raw), target, len(target))
        self.assertEqual(size, 512 + 1024 + 2048 + 6)
        self.assertEqual(
            scales.lib.unpack_scales(target, size, restored, len(raw)), size
        )
        self.assertEqual(restored.raw, raw)
        self.assertEqual(
            scales.lib.unpack_scales(target, size - 1, restored, len(raw)), 0
        )
        self.assertEqual(scales.lib.pack_scales(raw, len(raw), target, size - 1), 0)

    def test_invalid_sizes_and_width(self):
        src = bytes(2048)
        dst = ct.create_string_buffer(4096)
        self.assertEqual(scales.lib.pack_scales(src, 2047, dst, 4096), 0)
        self.assertEqual(scales.lib.unpack_scales(src, 2048, dst, 2048), 0)
        self.assertEqual(scales.lib.unpack_scales(bytes([17, 2]), 2, dst, 2048), 0)
        self.assertEqual(scales.lib.unpack_scales(src, 2048, dst, 1), 0)

    def test_guard_against_bad_record(self):
        raw = bytes([123, 124, 125, 126]) * (scales.BLOCK // 4)
        packed = ct.create_string_buffer(scales.BLOCK)
        size = scales.lib.pack_scales(raw, len(raw), packed, len(packed))
        with tempfile.TemporaryFile() as file:
            count = scales.aligned(size)
            file.write(packed.raw[:count])
            file.flush()
            store = scales.Sidecar.__new__(scales.Sidecar)
            store.fd = file.fileno()
            store.index = [[(0, size, zlib.crc32(raw))]]
            dest = np.empty(len(raw), np.uint8)
            self.assertEqual(store.read(0, 0, dest), count)
            self.assertEqual(dest.tobytes(), raw)
            os.pwrite(store.fd, bytes([packed.raw[5] ^ 1]), 5)
            with self.assertRaises(ValueError):
                store.read(0, 0, dest)
            file.truncate(513)
            with self.assertRaises(EOFError):
                store.read(0, 0, dest)

    def test_alignment(self):
        for n in (1, 4096, 16837, scales.MATRIX, scales.BLOCK):
            buf = scales.space(n)
            self.assertEqual(buf.nbytes, n)
            self.assertEqual(buf.ctypes.data % scales.PAGE, 0)
            self.assertLess(scales.aligned(n) - n, scales.PAGE)


class PolicyTests(unittest.TestCase):
    def test_limit_zero(self):
        plan = Planner(0)
        plan.tick(True, {})
        self.assertEqual(plan.decide([7], {7: 6}, {}), [])

    def test_steady_reuse_beats_long_idle(self):
        plan = Planner(3, decay=0.6, budget=2, margin=0.1)
        slots = {}
        for ids in ([7, 8, 9],) * 3 + ([7, 8, 20],) * 24:
            plan.tick(True, slots)
            writes = plan.decide(ids, dict.fromkeys(ids, 1), slots)
            slots.update(writes)
            self.assertLessEqual(len(slots), 3)
            self.assertEqual(len(set(slots.values())), len(slots))
        self.assertEqual(set(slots), {7, 8, 20})
        self.assertLessEqual(plan.writes, 6)

    def test_prefill_reserve_and_repeated_ids(self):
        plan = Planner(20, prompt_share=0.35)
        slots = {}
        plan.tick(False, slots)
        keys = list(range(16))
        updates = plan.decide(keys, dict.fromkeys(keys, 4), slots)
        self.assertEqual(len(updates), 7)
        slots.update(updates)
        plan.tick(True, slots)
        extra = plan.decide(keys, dict.fromkeys(keys, 1), slots)
        self.assertTrue(all(k not in slots for k, _ in extra))
        slots.update(extra)
        self.assertEqual(set(slots.values()), set(range(16)))


if __name__ == "__main__":
    unittest.main()
