"""Compare every data source against independent matrix and scale reads."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import json
import os
from types import SimpleNamespace

from bank import PairBank
import identity
from scales import PROJECTIONS


def exercise(runtime, bits):
    count = Counter()

    def record(k, n):
        count[k] += n

    runtime.record = record
    # Keep enough rows outside RAM to exercise the disk reader.
    with closing(PairBank(runtime, bits, False, hot_rows=2)) as bank:
        for sweep in range(10):
            bank.verifying = sweep >= 2
            for layer in (0, 1):
                experts = [2, 3, 8] if (sweep, layer) != (8, 1) else [13, 1, 30]
                prefix = f"language_model.layers.{layer}.ffn.experts."
                fields = [k for k in runtime.layout if k.startswith(prefix)]
                got = bank.fetch(layer, fields, experts, experts * 2)
                for field in fields:
                    info = runtime.layout[field]
                    span = info["length"] // 384
                    projection = PROJECTIONS.index(field.split(".")[-2])
                    for i, expert in enumerate(experts):
                        ref = os.pread(
                            runtime.fd(info["file"]),
                            span,
                            info["start"] + expert * span,
                        )
                        if bank.codec and field.endswith(".weight"):
                            ref = ref.translate(
                                bank.codec.luts[projection][2].tobytes()
                            )
                        if ref != memoryview(got[field][i]).cast("B"):
                            raise ValueError((bits, field, expert, sweep))
        paths = (
            "pair_direct",
            "pair_misses",
            "ram_hits",
            "prefetch_use",
            "prefetch_waste",
        )
        if not all(count[k] > 0 for k in paths):
            raise RuntimeError("Incomplete path coverage")
        conversions = count["pair_misses"] if bank.codec else 0
        if count["pair_recode"] != conversions:
            raise ValueError("Inconsistent matrix conversion count")
        reads = count["pair_direct"] + count["prefetch_issued"]
        if count["ssd_expert_bytes"] != reads * bank.stride + count["scale_bytes"]:
            raise ValueError("Inconsistent expert read counts")
        print("verified", bits, {k: count[k] for k in paths}, flush=True)


def verify():
    files = {}
    with ExitStack() as stack:

        def fd(name):
            if name not in files:
                files[name] = stack.enter_context((identity.MODEL / name).open("rb"))
            return files[name].fileno()

        env = SimpleNamespace(
            root=identity.ROOT,
            layout=json.loads((identity.ROOT / "layout.json").read_text()),
            pool=stack.enter_context(ThreadPoolExecutor(6)),
            fd=fd,
        )
        for bits in ("4", "3.5", "3"):
            exercise(env, bits)
