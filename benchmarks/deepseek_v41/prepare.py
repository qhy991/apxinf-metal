"""Validate this checkpoint and stage the small, reusable files on the internal disk."""

import hashlib
import json
import os
import shutil
from math import prod

import identity
from expert_io import RESERVE

LAYOUT = "1dfa39789a86f99095032701fd2cdfc48fa862c4dda7a9e65516ffa5437595cf"


def inventory():
    model = identity.MODEL
    identity.verify_metadata()
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    layout = {}
    for shard in sorted(model.glob("model-*.safetensors")):
        with shard.open("rb") as src:
            size = int.from_bytes(src.read(8), "little")
            if not 0 < size <= 100 << 20:
                raise ValueError(shard.name)
            header = json.loads(src.read(size))
        end = 0
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, stop = meta["data_offsets"]
            if index[key] != shard.name or key in layout or not 0 <= start < stop:
                raise ValueError(key)
            end = max(end, stop)
            layout[key] = dict(
                file=shard.name,
                start=size + 8 + start,
                length=stop - start,
                shape=meta["shape"],
                dtype=meta["dtype"],
            )
        if end + 8 + size != shard.stat().st_size:
            raise ValueError(f"Wrong shard length for {shard.name}")
    raw = json.dumps(layout).encode()
    if layout.keys() != index.keys() or hashlib.sha256(raw).hexdigest() != LAYOUT:
        raise ValueError("This checkpoint has an unsupported tensor layout")
    return raw, layout


def is_dense(key):
    return key.startswith("language_model.") and not any(
        word in key for word in (".mtp.", ".engram.embed.", ".experts.", "embed.weight")
    )


def stage():
    raw, layout = inventory()
    root = identity.ROOT
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Choose an empty cache directory")
    required = sum(t["length"] for key, t in layout.items() if is_dense(key))
    if shutil.disk_usage(root).free < required + (5 << 30) + RESERVE:
        raise OSError("Insufficient space for the dense tensors and scale cache")
    dense = root / "dense"
    dense.mkdir()
    (root / "layout.json").write_bytes(raw)
    for key, t in layout.items():
        if not is_dense(key):
            continue
        count = t["length"]
        if not prod(t["shape"]) or "/" in key:
            raise ValueError(key)
        with (
            (identity.MODEL / t["file"]).open("rb") as src,
            (dense / key).open("xb") as dst,
        ):
            src.seek(t["start"])
            while count:
                data = src.read(min(count, 8 << 20))
                if not data:
                    raise EOFError(key)
                count -= dst.write(data)
    with identity.MANIFEST.open("x") as fd:
        json.dump(identity.fingerprint(), fd, indent=2)
    import scales

    scales.build()
    import calibrate

    calibrate.main()
    identity.check()
    digest = hashlib.sha256((root / "tables.json").read_bytes()).hexdigest()
    with (root / "ready.json").open("x") as fd:
        json.dump(dict(table_sha256=digest, format=1), fd)
        fd.flush()
        os.fsync(fd.fileno())
