"""Stream an exact temporary MXFP8 copy of the attention output factors."""

import fcntl
import os
import tempfile
from time import perf_counter
import numpy as np
import mlx.core as mx
from scales import space


class Factors:
    def __init__(self, runtime):
        self.env = runtime
        self.source = runtime.dense
        self.tensor = runtime.tensor
        self.f = tempfile.TemporaryFile(dir=runtime.root)
        self.fd = self.f.fileno()
        fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        fcntl.fcntl(self.fd, fcntl.F_RDAHEAD, 0)
        self.index = {}

    def read(self, name):
        if name not in self.index:
            return self.source(name)
        start, size, *_ = self.index[name]
        buf = space(size)
        if os.preadv(self.fd, [buf], start) != size:
            raise EOFError(name)
        return buf

    def load(self, name, rows=None, prepared=None):
        if name not in self.index:
            return self.tensor(name, rows, prepared)
        if rows is not None:
            raise ValueError("Unexpected row gather in output factor")
        _, size, split, shape, scales = self.index[name]
        raw = self.read(name) if prepared is None else prepared.pop(name)
        if raw.nbytes != size or raw.dtype != np.uint8:
            raise ValueError("Wrong packed output factor")
        words = mx.asarray(raw[:split].view(np.uint32).reshape(shape), copy=False)
        scale = mx.asarray(raw[split:].reshape(scales), copy=False)
        self.env.record("factor_read_bytes", size)
        return self.env.unpack_exact((words, scale))

    def attach(self):
        runtime = self.env
        start = perf_counter()
        pos = 0
        original_bytes = 0
        if runtime.compact:
            raise RuntimeError("Expected a fresh context")
        for i in range(40):
            name = f"language_model.layers.{i}.attn.wo_a.weight"
            x = self.tensor(name)
            w, s = mx.quantize(x, mode="mxfp8", bits=8, group_size=32)
            mx.eval(w, s)
            if w.dtype != mx.uint32 or s.dtype != mx.uint8:
                raise ValueError("Invalid factor storage")
            size = w.nbytes + s.nbytes
            planes = [np.asarray(w), np.asarray(s)]
            if os.pwritev(self.fd, planes, pos) != size:
                raise IOError(name)
            self.index[name] = (pos, size, w.nbytes, w.shape, s.shape)
            restored = self.load(name)
            if not mx.array_equal(x.view(mx.uint16), restored.view(mx.uint16)).item():
                raise ValueError(f"Lossy factor {i}")
            original_bytes += x.nbytes
            pos += size
            del x, restored, planes, w, s
        if runtime.metrics.pop("factor_read_bytes", 0) != pos:
            raise RuntimeError("Incomplete factor validation")
        runtime.log(
            "exact_factors",
            len(self.index),
            original_bytes,
            pos,
            perf_counter() - start,
        )
        runtime.dense = self.read
        runtime.tensor = self.load

    def close(self):
        self.env.dense = self.source
        self.env.tensor = self.tensor
        self.f.close()
