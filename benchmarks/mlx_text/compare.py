"""Check the fixed-length Qwen3.5 comparison. Never treat a prefix as a drawing."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench import PROMPT
from profiles import PROFILES, sha256

ORDER = (8, 4, 4, 8, 4, 8, 8, 4, 8, 4, 4, 8)


def read_trial(directory):
    data = json.loads((directory / "metrics.json").read_bytes())
    tokens = json.loads((directory / "tokens.json").read_bytes())
    if len(tokens) != 128 or sha256(json.dumps(tokens).encode()) != data["token_sha"]:
        raise ValueError(f"Wrong token trace in {directory}")
    if sha256((directory / "output.txt").read_bytes()) != data["text_sha"]:
        raise ValueError(f"Wrong text in {directory}")
    return data


def summarize(trials):
    if len(trials) != len(ORDER):
        raise ValueError("Expected three rounds of four requests")
    prompt_sha = sha256(PROMPT.read_text().strip().encode())
    signatures = {}
    rates = {4: [], 8: []}
    for bits, row in zip(ORDER, trials, strict=True):
        name = f"q35-4b-q{bits}"
        if (
            row["profile"] != name
            or row["bits"] != bits
            or row["quantized_projections"] != PROFILES[name].quantized_linears
            or row["task"] != "prefix"
            or row["failure"]
            or row["output_tokens"] != 128
            or row["prompt_sha"] != prompt_sha
            or row["draft_depth"]
            or not row.get("arithmetic_ok")
            or not math.isfinite(row["decode_s"])
            or row["decode_s"] <= 0
            or not math.isclose(row["tok_s"], 127 / row["decode_s"])
        ):
            raise ValueError(f"Inconsistent prefix measurement for {name}")
        signature = (
            row["config_sha"],
            row["token_sha"],
            row["text_sha"],
            row["prompt_tokens"],
        )
        if signatures.setdefault(bits, signature) != signature:
            raise ValueError(f"Changed input, configuration or output for {name}")
        rates[bits].append(row["tok_s"])
    if signatures[4][-1] != signatures[8][-1]:
        raise ValueError("Different prompt lengths")
    deltas = []
    for i in range(0, len(trials), 2):
        q4, q8 = sorted(trials[i : i + 2], key=lambda r: r["bits"])
        deltas.append(100 * (q4["tok_s"] / q8["tok_s"] - 1))
    return dict(
        median_tok_s={b: median(values) for b, values in rates.items()},
        paired_change_pct=deltas,
        median_change_pct=median(deltas),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "runs", type=Path, nargs=12, help="Output directories in execution order"
    )
    args = cli.parse_args()
    if len({p.resolve() for p in args.runs}) != 12:
        cli.error("Use distinct run directories")
    print(json.dumps(summarize([read_trial(p) for p in args.runs]), indent=2))
