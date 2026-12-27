"""Check independent bit layouts, all input symbols, and native bounds."""

from unittest import TestCase
import numpy as np
from codec import Pairs, lib


def reference(values, bits):
    group = {4: 2, 6: 4, 7: 8}[bits]
    frames = values.astype(int).reshape(-1, group, 16)
    tail = frames[:, -1]
    high = (1 << (8 - bits)) - 1
    vectors = [
        frames[:, i] + (((tail >> (i * (8 - bits))) & high) << bits)
        for i in range(group - 1)
    ]
    return np.stack(vectors, axis=1).flatten().astype(np.uint8)


def fixture(width):
    mask = (1 << width) - 1
    return [
        dict(
            name=name,
            encoder=[i & mask for i in range(256)],
            decoder=list(range(mask + 1)),
        )
        for name in ("w1", "w3", "w2")
    ]


class Native(TestCase):
    def test_invalid_codebook(self):
        entries = fixture(6)
        entries[2]["encoder"][7] = 65
        with self.assertRaises(ValueError):
            Pairs(6, records=entries)

    def test_layout_and_reconstruction(self):
        rng = np.random.default_rng(100)
        for width in (4, 6, 7):
            for enc, dec, lut in Pairs(width, records=fixture(width)).luts:
                a = rng.integers(0, 256, size=8192, dtype=np.uint8)
                a[:256] = np.arange(256)
                target = dec[enc[a]]
                expected = reference(enc[a], width)
                buf = np.full(len(expected) + 32, 191, np.uint8)
                dst = buf[16:-16]
                out = np.zeros_like(a)
                args = (a.ctypes.data, len(a), dst.ctypes.data, len(dst))
                self.assertTrue(lib.compact(*args, enc.ctypes.data, width))
                np.testing.assert_array_equal(dst, expected)
                self.assertTrue(np.all(buf[:16] == 191) and np.all(buf[-16:] == 191))
                self.assertTrue(
                    lib.restore(
                        dst.ctypes.data,
                        len(dst),
                        out.ctypes.data,
                        len(out),
                        dec.ctypes.data,
                        width,
                    )
                )
                np.testing.assert_array_equal(out, target)
                self.assertTrue(lib.recode(a.ctypes.data, len(a), lut.ctypes.data))
                np.testing.assert_array_equal(a, target)
                self.assertTrue(lib.compact(*args, enc.ctypes.data, width))
                np.testing.assert_array_equal(dst, expected)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            Pairs(5)
        codec = Pairs(6, records=fixture(6))
        x = np.ones(4096, np.uint8)
        with self.assertRaises(ValueError):
            codec.recode(0, x)
        args = [x.ctypes.data, len(x), x.ctypes.data, 1, x.ctypes.data, 6]
        self.assertFalse(lib.compact(*args))
        self.assertFalse(lib.restore(*args))
        self.assertFalse(lib.recode(x.ctypes.data, 3, x.ctypes.data))
        self.assertTrue(np.all(x == 1))
