"""Runtime state for one CLI request. Keep the MLX model on the caller thread."""

import os
import json
import time
import functools
import fcntl
import identity
from scales import space
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from omlx.patches.deepseek_v41 import language
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding
from omlx.patches.deepseek_v41.loading import set_module
from omlx.patches.deepseek_v41.quantization import QuantizedProjection

root = identity.ROOT
path = identity.MODEL
bank = draft_bank = model = tok = None
AHEAD = 2
raw = json.loads((path / "config.json").read_text())
cfg = ModelConfig.from_dict(raw)
cfg.bos_sink_guard = True
cfg.preserve_mtp = False
cfg.vision_n_layers = 0
layout = json.loads((root / "layout.json").read_text())
fmt = raw["omlx_deepseek_v41"]
specs = fmt["quantized_modules"]
clock = time.perf_counter
start = clock()
mx.set_cache_limit(128 << 20)
mx.set_memory_limit(8 << 30)
pool = ThreadPoolExecutor(max_workers=6)
prefetch = ThreadPoolExecutor(max_workers=1)
nvme = ThreadPoolExecutor(max_workers=4)
pending = {}
compact = {}
compact_ready = False
metrics = {}
routes = []


def record(key, value):
    metrics[key] = metrics.get(key, 0) + value


types = {
    "BF16": np.uint16,
    "U8": np.uint8,
    "F32": np.float32,
    "U32": np.uint32,
    "I32": np.int32,
}


def log(*a):
    print(
        round(clock() - start, 2),
        *a,
        "MLX MiB",
        mx.get_active_memory() >> 20,
        flush=True,
    )


descriptors = []


@functools.lru_cache(None)
def fd(file):
    f = os.open(path / file, os.O_RDONLY)
    descriptors.append(f)
    fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
    fcntl.fcntl(f, fcntl.F_RDAHEAD, 0)
    return f


def dense(k):
    t = layout[k]
    size = t["length"]
    if size < 1048576:
        return small_dense(k)
    data = space(size)
    with (root / "dense" / k).open("rb", buffering=0) as f:
        fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        fcntl.fcntl(f, fcntl.F_RDAHEAD, 0)

        def stripe(begin):
            dest = data[begin : begin + (4 << 20)]
            if os.preadv(f.fileno(), [dest], begin) != dest.nbytes:
                raise EOFError(k)

        list(nvme.map(stripe, range(0, size, 4 << 20)))
    return data.view(types[t["dtype"]]).reshape(t["shape"])


@functools.lru_cache(None)
def small_dense(k):
    t = layout[k]
    return np.fromfile(root / "dense" / k, dtype=types[t["dtype"]]).reshape(t["shape"])


def stage(fields):
    return {k: dense(k) for k in fields}


def tensor(k, rows=None, prepared=None):
    if k in compact:
        return unpack_exact(compact[k])
    t = layout[k]
    shape = t["shape"]
    dtype = types[t["dtype"]]
    if rows is None:
        data = dense(k) if prepared is None else prepared.pop(k)
    else:
        width = t["length"] // shape[0]
        file = fd(t["file"])

        data = np.empty((len(rows), *shape[1:]), dtype=dtype)

        def direct(j):
            offset = t["start"] + int(rows[j]) * width
            if os.preadv(file, [data[j]], offset) != width:
                raise EOFError(k)

        tic = clock()
        list(pool.map(direct, range(len(rows))))
        record("embed_s", clock() - tic)
    x = mx.asarray(data, copy=False) if data.nbytes >= 1048576 else mx.array(data)
    x = x.view(mx.bfloat16) if t["dtype"] == "BF16" else x
    if compact_ready and k.endswith(".attn.wo_a.weight"):
        packed = mx.quantize(x, mode="mxfp8", bits=8, group_size=32)
        if mx.array_equal(
            unpack_exact(packed).view(mx.uint16), x.view(mx.uint16)
        ).item():
            compact[k] = packed
        else:
            raise ValueError(f"not lossless: {k}")
    return x


def unpack_exact(packed):
    return mx.dequantize(
        *packed, mode="mxfp8", bits=8, group_size=32, dtype=mx.bfloat16
    )


def install(layer, prefix, keys, rows=None, prepared=None):
    for k in keys:
        if k.endswith(".scales"):
            continue
        name = k[len(prefix) :]
        spec = specs.get(k.removesuffix(".weight"))
        if spec:
            q = QuantizedProjection(
                tensor(k, rows, prepared),
                tensor(k[:-6] + "scales", rows, prepared),
                **spec,
            )
            set_module(layer, name[:-7], q)
        else:
            set_module(layer, name, tensor(k, rows, prepared))


class Routed(nn.Module):
    quantizes_input = True

    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix
        self.fields = [k for k in layout if k.startswith(prefix)]
        if len(self.fields) != 6:
            raise ValueError(
                "Expected three expert projections and three scale tensors"
            )

    def __call__(
        self, x, indices, weights=None, sorted_indices=False, *, input_quantized=False
    ):
        ids, local = np.unique(np.asarray(indices).reshape(-1), return_inverse=True)
        routes.append(np.asarray(indices).reshape(-1, 6).tolist())
        if len(ids) > 128 or ids.max() >= 384:
            raise ValueError("route limit")
        expert = language.Expert(cfg, True)
        layer = int(self.prefix.split(".")[2])
        prepared = bank.fetch(layer, self.fields, ids, np.asarray(indices).reshape(-1))
        install(expert, self.prefix, self.fields, prepared=prepared)
        remap = mx.array(local.reshape(indices.shape), dtype=indices.dtype)
        result = expert(
            x,
            remap,
            weights,
            sorted_indices=sorted_indices,
            input_quantized=input_quantized,
        )
        mx.eval(result)
        return result


class StreamBlock(nn.Module):
    _tensor_group = None

    def __init__(self, i, original):
        super().__init__()
        self.i = i
        self.prefix = f"language_model.layers.{i}."
        self.fields = [
            k
            for k in layout
            if k.startswith(self.prefix)
            and ".experts." not in k
            and ".engram." not in k
        ]
        self.routes = Routed(self.prefix + "ffn.experts.")
        if i in cfg.engram_layer_ids:
            self.engram = original.engram
            p = self.prefix + "engram."
            e = fmt["engram_tables"][p + "embed"]
            self.engram.embed = DiskEngramEmbedding(
                path / e["weight_file"],
                e["weight_key"],
                e["scale_key"],
                path / e["scale_file"],
                group_size=e["group_size"],
            )
            install(
                self.engram,
                p,
                [k for k in layout if k.startswith(p) and ".embed." not in k],
            )

    def __call__(self, *a, **kw):
        if self.i % 5 == 0:
            log("layer", self.i)
        future = pending.pop(self.i, None)
        depth = AHEAD if compact_ready else 1
        for index in range(self.i + 1, min(cfg.n_layers, self.i + depth + 1)):
            nxt = model.layers[index]
            if index not in pending:
                pending[index] = prefetch.submit(
                    stage, [k for k in nxt.fields if k not in compact]
                )
        tic = clock()
        block = language.Block(cfg, self.i)
        block.ffn.experts = self.routes
        if "engram" in self:
            block.engram = self.engram
        install(
            block,
            self.prefix,
            self.fields,
            prepared=future.result() if future else None,
        )
        block.eval()
        record("dense_prepare_s", clock() - tic)
        result = block(*a, **kw)
        mx.eval(*result)
        return result


class Embedding(nn.Module):
    def __call__(self, ids):
        return tensor(
            "language_model.embed.weight", np.asarray(ids).reshape(-1)
        ).reshape(*ids.shape, cfg.dim)
