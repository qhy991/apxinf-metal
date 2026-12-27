"""Lossless side file of scale planes, with one page-aligned extent per routed expert."""

import ctypes as ct
import hashlib
import fcntl
import os
import json
import time
import zlib

import numpy as np
import identity

here = identity.ROOT
data_path = here / "scales.pack"
index_path = here / "scales.json"
PAGE = 16384
SCALE = 368640
BLOCK = 3 * SCALE
MATRIX = 5898240
WEIGHTS = MATRIX * 3
PROJECTIONS = ("w1", "w3", "w2")
lib = ct.CDLL(str(identity.BUILD / "libscale.dylib"))
for fn in (lib.pack_scales, lib.unpack_scales):
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_size_t


def aligned(n):
    return (n + PAGE - 1) // PAGE * PAGE


def space(n):
    backing = np.empty(n + PAGE, np.uint8)
    start = (-backing.ctypes.data) % PAGE
    return backing[start : start + n]


def fingerprint():
    return hashlib.sha256(identity.MANIFEST.read_bytes()).hexdigest()


def build():
    identity.check()
    t0 = time.perf_counter()
    metadata = json.loads((here / "layout.json").read_text())
    tmp = here / "scales.pack.building"
    if data_path.exists() or index_path.exists():
        raise FileExistsError("The scale archive already exists")
    index = []
    offset = raw_bytes = packed_bytes = 0
    dst = space(aligned(BLOCK * 2))
    back = np.empty(BLOCK, np.uint8)
    row = np.empty(BLOCK, np.uint8)
    with tmp.open("xb", buffering=0) as f:
        fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        for layer in range(40):
            arrays = []
            for name in PROJECTIONS:
                field = f"language_model.layers.{layer}.ffn.experts.{name}.scales"
                spec = metadata[field]
                if spec["dtype"] != "U8" or spec["length"] != 384 * SCALE:
                    raise ValueError(field)
                with (identity.MODEL / spec["file"]).open("rb", buffering=0) as src:
                    fcntl.fcntl(src.fileno(), fcntl.F_NOCACHE, 1)
                    src.seek(spec["start"])
                    plane = np.empty((384, SCALE), np.uint8)
                    if src.readinto(plane) != plane.nbytes:
                        raise EOFError(field)
                    arrays.append(plane)
            entries = []
            for i in range(384):
                for a, x in enumerate(arrays):
                    row[a * SCALE : (a + 1) * SCALE] = x[i]
                n = lib.pack_scales(row.ctypes.data, BLOCK, dst.ctypes.data, dst.nbytes)
                if (
                    not n
                    or lib.unpack_scales(dst.ctypes.data, n, back.ctypes.data, BLOCK)
                    != n
                    or not np.array_equal(row, back)
                ):
                    raise ValueError((layer, i))
                size = aligned(n)
                dst[n:size] = 0
                if f.write(dst[:size]) != size:
                    raise IOError("Short write")
                entries.append([offset, n, zlib.crc32(row)])
                offset += size
                packed_bytes += n
                raw_bytes += BLOCK
            index.append(entries)
            print(layer, round(time.perf_counter() - t0, 2), offset, flush=True)
        os.fsync(f.fileno())
    identity.check()
    tmp.rename(data_path)
    result = dict(
        version=1,
        checkpoint=fingerprint(),
        records=40 * 384,
        raw_bytes=raw_bytes,
        compressed_bytes=packed_bytes,
        file_bytes=offset,
        mtime=data_path.stat().st_mtime_ns,
        build_s=time.perf_counter() - t0,
        index=index,
    )
    with index_path.open("x") as f:
        json.dump(result, f)
    print({k: v for k, v in result.items() if k != "index"})


class Sidecar:
    def __init__(self):
        obj = json.loads(index_path.read_text())
        st = data_path.stat()
        if (
            obj["version"] != 1
            or obj["checkpoint"] != fingerprint()
            or obj["mtime"] != st.st_mtime_ns
            or obj["file_bytes"] != st.st_size
        ):
            raise RuntimeError("Wrong scale file for this checkpoint")
        self.index = obj["index"]
        if len(self.index) != 40 or any(len(group) != 384 for group in self.index):
            raise ValueError("Scale record count")
        at = 0
        for group in self.index:
            for offset, n, _ in group:
                if offset != at or not 0 < n <= 2 * BLOCK:
                    raise ValueError("Scale range")
                at += aligned(n)
        if at != st.st_size:
            raise ValueError("Scale file length")
        self.fd = os.open(data_path, os.O_RDONLY)
        fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        fcntl.fcntl(self.fd, fcntl.F_RDAHEAD, 0)

    def read(self, layer, idx, dst):
        if dst.nbytes != BLOCK or not dst.flags.c_contiguous or dst.dtype != np.uint8:
            raise ValueError("Scale destination")
        offset, n, check = self.index[layer][idx]
        count = aligned(n)
        src = space(count)
        if os.preadv(self.fd, [src], offset) != count:
            raise EOFError((layer, idx))
        if (
            lib.unpack_scales(src.ctypes.data, n, dst.ctypes.data, BLOCK) != n
            or zlib.crc32(dst) != check
        ):
            raise ValueError(("Bad scale row", layer, idx))
        return count

    def close(self):
        os.close(self.fd)


if __name__ == "__main__":
    build()
