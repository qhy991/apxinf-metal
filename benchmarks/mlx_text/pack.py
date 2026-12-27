"""Convert dense matrix rows in bounded chunks. Never modify the source."""

import json
from math import prod
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import mlx.core as mx
from profiles import PROFILES, checkpoint, sha256


def pack_dense(root, stage, config, bits):
    source_dtype = config.get("dtype", config.get("torch_dtype"))
    paths = sorted(root.glob("model*.safetensors"))
    index = root / "model.safetensors.index.json"
    expected = json.loads(index.read_bytes())["weight_map"] if index.exists() else {}
    seen = {}
    pending = {}
    mapping = {}
    total = 0
    sources = {}
    blocks = 0
    part = 0
    count = 0
    mx.set_cache_limit(96 << 20)
    mx.set_memory_limit(4 << 30)

    def flush():
        nonlocal part, blocks
        if not pending:
            return
        part += 1
        filename = f"model-{part:05d}.safetensors"
        mx.save_safetensors(str(stage / filename), pending, metadata={"format": "mlx"})
        mapping.update({key: filename for key in pending})
        pending.clear()
        blocks = 0
        mx.clear_cache()

    for path in paths:
        print("reading", path.name, flush=True)
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 1 <= n <= 128 << 20:
                raise ValueError(n)
            raw = f.read(n)
            sources[path.name] = [
                path.stat().st_size,
                path.stat().st_mtime_ns,
                sha256(raw),
            ]
            head = json.loads(raw)
            end = 0
            for k, v in sorted(
                ((k, v) for k, v in head.items() if k != "__metadata__"),
                key=lambda kv: kv[1]["data_offsets"][0],
            ):
                shape = v["shape"]
                start, stop = v["data_offsets"]
                if len(shape) not in (1, 2) or not all(
                    type(d) is int and d > 0 for d in shape
                ):
                    raise ValueError(f"Unexpected tensor shape for {k}")
                dtype = {"BF16": np.uint16, "F32": np.float32}[v["dtype"]]
                if (
                    start != end
                    or stop - start != prod(shape) * np.dtype(dtype).itemsize
                    or stop > sources[path.name][0] - 8 - n
                    or k in seen
                ):
                    raise ValueError(k)
                seen[k] = path.name
                end = stop
                if config.get("tie_word_embeddings") and k == "lm_head.weight":
                    f.seek(stop - start, 1)
                    continue
                is_matrix = len(shape) == 2
                if is_matrix and (
                    shape[1] % 64
                    or not k.endswith(".weight")
                    or v["dtype"] != ("F32" if source_dtype == "float32" else "BF16")
                ):
                    raise ValueError(k)
                out = [[], [], []] if is_matrix else [[]]
                row_bytes = (stop - start) // shape[0]
                step = max(1, (16 << 20) // row_bytes)
                for offset in range(0, shape[0], step):
                    rows = min(step, shape[0] - offset)
                    data = f.read(rows * row_bytes)
                    if len(data) != rows * row_bytes:
                        raise EOFError(k)
                    a = mx.array(
                        np.frombuffer(data, dtype=dtype).reshape((rows, *shape[1:]))
                    )
                    x = (
                        a.view(mx.bfloat16)
                        if dtype == np.uint16
                        else a.astype(mx.bfloat16)
                    )
                    values = (
                        mx.quantize(x, group_size=64, bits=bits, mode="affine")
                        if is_matrix
                        else [x]
                    )
                    mx.eval(*values)
                    for bucket, val in zip(out, values, strict=True):
                        bucket.append(val)
                prefix = k.removesuffix("weight")
                keys = [k, prefix + "scales", prefix + "biases"] if is_matrix else [k]
                for key, tensors in zip(keys, out, strict=True):
                    if key in pending or key in mapping:
                        raise ValueError(f"Duplicate key {key}")
                    z = (
                        mx.concatenate(tensors, axis=0)
                        if len(tensors) > 1
                        else tensors[0]
                    )
                    mx.eval(z)
                    pending[key] = z
                    total += z.nbytes
                    blocks += z.nbytes
                count += int(is_matrix)
                if blocks >= 360 << 20:
                    flush()
            if end + 8 + n != path.stat().st_size:
                raise ValueError(path)
    if (index.exists() and seen != expected) or "model.embed_tokens.weight" not in seen:
        raise ValueError("Shard index mismatch")
    flush()
    config["torch_dtype"] = "bfloat16"
    if "dtype" in config:
        config["dtype"] = "bfloat16"
    config["quantization"] = dict(group_size=64, bits=bits, mode="affine")
    (stage / "config.json").write_text(json.dumps(config, indent=2))
    (stage / "model.safetensors.index.json").write_text(
        json.dumps(dict(metadata={"total_size": total}, weight_map=mapping), indent=2)
    )
    return dict(shards=sources, bytes=total, matrices=count)


def pack_q35(root, stage, bits):
    # Let the architecture-aware loader handle the language tower and tied head.
    from mlx_lm.utils import load_model, quantize_model, save_model, save_config

    raw = (root / "model.safetensors.index.json").read_bytes()
    files = set(json.loads(raw)["weight_map"].values())
    if files != {f.name for f in root.glob("model*.safetensors")}:
        raise ValueError("Shard inventory")
    mx.set_cache_limit(128 << 20)
    mx.set_memory_limit(7 << 30)
    model, config = load_model(root, lazy=True, strict=True, trust_remote_code=False)
    model, config = quantize_model(
        model, config, group_size=64, bits=bits, mode="affine"
    )
    for layer in model.layers:
        mx.eval(layer.parameters())
    mx.eval(model.parameters())
    save_model(stage, model, donate_model=True)
    save_config(config, stage / "config.json")
    return dict(index=sha256(raw), mode="text")


def prepare(name, root, dest):
    config, digest = checkpoint(root, name, source=True)
    profile = PROFILES[name]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose an output outside the source directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        if profile.family == "qwen3_5":
            details = pack_q35(root, stage, profile.bits)
        else:
            details = pack_dense(root, stage, config, profile.bits)
        copy_tokenizer(root, stage)
        details.update(
            model=name.split("-")[0],
            profile=name,
            config_sha=digest,
            group=64,
            bits=profile.bits,
        )
        (stage / "source.json").write_text(json.dumps(details, indent=2))
        checkpoint(stage, name)
        stage.rename(dest)
    print(f"PREPARED={name} BITS={profile.bits} PEAK_BYTES={mx.get_peak_memory()}")


def copy_tokenizer(root, stage):
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        src = root / filename
        if src.is_file():
            shutil.copyfile(src, stage / filename)
