"""Count committed tokens and logical I/O. Keep the prefill separate."""

from collections import Counter
import json
import math


def summarize(trace, tokens, bits, slots):
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    if not tokens or not records or len(records[0]["out"]) != 1:
        raise ValueError("Expected one initial token")
    if [t for r in records for t in r["out"]] != tokens or 1 in tokens[:-1]:
        raise ValueError("Inconsistent committed tokens")
    totals = Counter()
    accepted = checked = 0
    previous = 0
    for i, row in enumerate(records):
        if not math.isfinite(row["elapsed"]) or row["elapsed"] <= previous:
            raise ValueError("Invalid cycle timing")
        previous = row["elapsed"]
        target = row["target"]
        calls = len(row["routes"])
        if (
            not calls
            or target["pair_layers"] != calls
            or target["pair_bits_sum"] != calls * 2 * bits
        ):
            raise ValueError("Incomplete precision trace")
        if not i:
            continue
        emitted = row["out"]
        candidates = row["candidates"]
        if (
            not emitted
            or emitted != row["winners"][: len(emitted)]
            or emitted[:-1] != candidates[: len(emitted) - 1]
            or row["accepted"] != len(emitted) - 1
        ):
            raise ValueError("Unverified draft token")
        accepted += row["accepted"]
        checked += len(candidates)
        totals.update(target)
        totals.update(row["draft"])
    first = records[0]["elapsed"]
    decode = records[-1]["elapsed"] - first
    intervals = len(tokens) - 1
    return dict(
        bits=bits,
        slots=slots,
        prompt_tokens=records[0]["prompt_tokens"],
        output_tokens=len(tokens),
        eos=tokens[-1] == 1,
        first_s=first,
        decode_s=decode,
        tok_s=intervals / decode if intervals else None,
        cycles=len(records) - 1,
        accepted=accepted,
        checked=checked,
        checkpoint_expert_bytes=totals["t7_expert_bytes"],
        cache_expert_bytes=totals["ssd_expert_bytes"],
        hot_hits=totals["ram_hits"],
        prefetched=totals["prefetch_issued"],
        prefetch_hits=totals["prefetch_use"],
        converted_rows=totals["pair_recode"] if bits < 4 else 0,
    )
