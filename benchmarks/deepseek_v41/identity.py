import hashlib
import json
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = Path(
    os.environ.get("DS41_CACHE", SOURCE.parents[1] / "devlocal/ds41-pair-cache/cache")
)
MODEL = Path(os.environ.get("DS41_MODEL", "."))
MANIFEST = ROOT / "model-stamp.json"
BUILD = SOURCE.parents[1] / "devlocal/ds41-pair-cache/native"
EXPECTED = {
    "config.json": "3e7680d2023180fa83c3455d1cef2c50d8905e879dc650f9d2280783b64efc81",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    "model.safetensors.index.json": "cebcc12b3e694e63503466d3bdbec914878ac6caa2d47420d457f9d1acef1e9a",
}


def verify_metadata():
    for name, expected in EXPECTED.items():
        if hashlib.sha256((MODEL / name).read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Unexpected DeepSeek V4.1 Flash checkpoint metadata in {name}"
            )


def fingerprint():
    verify_metadata()
    metadata = dict(EXPECTED)
    metadata["model"] = str(MODEL.resolve())
    metadata["layout"] = hashlib.sha256((ROOT / "layout.json").read_bytes()).hexdigest()
    files = sorted(MODEL.glob("model-*.safetensors"))
    if len(files) != 82:
        raise ValueError("Expected 82 checkpoint shards")
    metadata["shards"] = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files
    }
    metadata["local"] = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in (ROOT / "dense").iterdir()
        if p.name.startswith("language_model.")
    }
    return metadata


def check():
    if fingerprint() != json.loads(MANIFEST.read_text()):
        raise ValueError("The checkpoint or cache changed. Prepare a new cache.")
