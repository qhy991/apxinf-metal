"""Supported local text checkpoints and their explicit conversion paths."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    family: str
    shape: tuple[int, int, int]  # hidden size, layer count, vocabulary
    bits: int
    quantized_linears: int
    source_dtype: str | None = None  # None means use the supplied checkpoint as is.


PROFILES = {
    "mini-bf16": Profile("llama", (2048, 42, 130560), 16, 0),
    "mini-q4": Profile("llama", (2048, 42, 130560), 4, 295, "bfloat16"),
    "mini-q8": Profile("llama", (2048, 42, 130560), 8, 295, "bfloat16"),
    "qwen3-bf16": Profile("qwen3", (1024, 28, 151936), 16, 0),
    "qwen3-q4": Profile("qwen3", (1024, 28, 151936), 4, 196, "bfloat16"),
    "qwen3-q8": Profile("qwen3", (1024, 28, 151936), 8, 196, "bfloat16"),
    "qwen2-q4": Profile("qwen2", (3584, 28, 152064), 4, 197, "bfloat16"),
    "s2-q4": Profile("qwen2", (3584, 28, 152064), 4, 197, "float32"),
    "q35-w8": Profile("qwen3_5", (1024, 24, 248320), 8, 183),
    "q35-4b-q4": Profile("qwen3_5", (2560, 32, 248320), 4, 248, "bfloat16"),
    "q35-4b-q8": Profile("qwen3_5", (2560, 32, 248320), 8, 248, "bfloat16"),
    "lfm-bf16": Profile("lfm3", (2048, 24, 128000), 16, 0),
    "lfm-q4": Profile("lfm3", (2048, 24, 128000), 4, 153),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_config(name: str, config: dict, *, source=False):
    profile = PROFILES[name]
    text = config.get("text_config", config)
    dims = tuple(
        text.get(k) for k in ("hidden_size", "num_hidden_layers", "vocab_size")
    )
    if (config["model_type"], dims) != (profile.family, profile.shape):
        raise ValueError(f"Wrong checkpoint architecture for {name}")
    if source and not profile.source_dtype:
        raise ValueError(f"Use {name} directly without preparation")
    expected = profile.source_dtype if source else "bfloat16"
    if text.get("dtype", text.get("torch_dtype")) != expected:
        raise ValueError(f"Expected {expected} for {name}")
    for key in ("quantization", "quantization_config"):
        q = config.get(key)
        if source or profile.bits == 16:
            if q:
                raise ValueError("Expected unquantized source weights")
        elif q or key == "quantization":
            if not q or (
                q.get("bits"),
                q.get("group_size"),
                q.get("mode", "affine"),
            ) != (profile.bits, 64, "affine"):
                raise ValueError(
                    f"Expected affine {profile.bits}-bit weights with group size 64"
                )


def checkpoint(root: Path, name: str, *, source=False):
    raw = (root / "config.json").read_bytes()
    config = json.loads(raw)
    check_config(name, config, source=source)
    if not (root / "tokenizer.json").is_file() or not any(
        root.glob("model*.safetensors")
    ):
        raise ValueError("Expected local safetensors and tokenizer.json")
    if not source and PROFILES[name].family == "qwen2":
        # Both Qwen2 variants share a shape and become BF16 + Q4 after conversion.
        detail = json.loads((root / "source.json").read_bytes())
        if detail["model"] != name.split("-")[0]:
            raise ValueError("Qwen2 source profile mismatch")
    return config, sha256(raw)
