"""Validated CPU pair quantization for aligned MXFP4 planes."""

import ctypes as ct
import json
import identity
import numpy as np
from scales import MATRIX, PAGE, PROJECTIONS

here = identity.ROOT
lib = ct.CDLL(str(identity.BUILD / "libpairs.dylib"))
p = ct.c_void_p
z = ct.c_size_t
lib.recode.argtypes = [p, z, p]
for fun in (lib.compact, lib.restore):
    fun.argtypes = [p, z, p, z, p, ct.c_int]


def address(view, length):
    b = memoryview(view)
    if not b.c_contiguous or b.readonly or b.nbytes != length:
        raise ValueError("Expected writable contiguous plane of the exact size")
    return ct.addressof(ct.c_ubyte.from_buffer(b))


class Pairs:
    def __init__(self, bits, *, records=None):
        if bits not in (4, 6, 7):
            raise ValueError("Unsupported bits per pair")
        self.bits = bits
        self.size = MATRIX * bits // 8
        self.stride = self.size * 3
        assert self.size % PAGE == 0
        self.luts = []
        if records is None:
            records = json.loads((here / "tables.json").read_text())["profiles"][
                str(bits)
            ]
        for name, entry in zip(PROJECTIONS, records, strict=True):
            enc = np.array(entry["encoder"], dtype=np.uint8)
            dec = np.array(entry["decoder"], dtype=np.uint8)
            if (
                entry["name"] != name
                or enc.shape != (256,)
                or dec.shape != (1 << bits,)
                or enc.max() >= len(dec)
                or len(set(dec)) != len(dec)
            ):
                raise ValueError("Bad codebook")
            if not np.array_equal(enc[dec], np.arange(1 << bits)):
                raise ValueError("Encoding mismatch after restoration")
            self.luts.append((enc, dec, dec[enc]))

    def recode(self, col, view):
        src = address(view, MATRIX)
        if not lib.recode(src, MATRIX, self.luts[col][2].ctypes.data):
            raise ValueError("Pair mapping")

    def pack(self, col, src, dst):
        a = address(src, MATRIX)
        b = address(dst, self.size)
        if not lib.compact(
            a, MATRIX, b, self.size, self.luts[col][0].ctypes.data, self.bits
        ):
            raise ValueError("Packing")

    def expand(self, col, src, dst):
        a = address(src, self.size)
        b = address(dst, MATRIX)
        if not lib.restore(
            a, self.size, b, MATRIX, self.luts[col][1].ctypes.data, self.bits
        ):
            raise ValueError("Expansion")
