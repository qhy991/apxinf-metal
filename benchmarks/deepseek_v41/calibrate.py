"""Fit sign-symmetric byte dictionaries on a disjoint sample of expert weights."""

import json
import os
import numpy as np
import identity
from scales import MATRIX, BLOCK, PROJECTIONS, Sidecar

here = identity.ROOT
levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=float)
full = np.concatenate((levels, -levels))
idx = np.arange(256)
points = np.stack([full[idx & 15], full[idx >> 4]], axis=1)
dist = np.square(points[:, None] - points[None, :]).sum(axis=2)
layout = json.loads((here / "layout.json").read_text())


def sample(layer, expert, col):
    key = f"language_model.layers.{layer}.ffn.experts.{PROJECTIONS[col]}.weight"
    t = layout[key]
    with (identity.MODEL / t["file"]).open("rb", buffering=0) as f:
        data = os.pread(f.fileno(), MATRIX, t["start"] + MATRIX * expert)
    if len(data) != MATRIX:
        raise EOFError(key)
    return np.frombuffer(data, dtype=np.uint8)


def observe(side, pairs):
    result = np.zeros((3, 256))
    scale = np.empty(BLOCK, np.uint8)
    for layer, expert in pairs:
        side.read(layer, expert, scale)
        for col, exps in enumerate(scale.reshape(3, -1)):
            data = sample(layer, expert, col)
            if not 80 <= exps.min() <= exps.max() <= 150:
                raise ValueError("Unexpected MXFP4 scale range")
            w = np.exp2(2 * (exps.astype(float) - 127))
            result[col] += np.bincount(data, weights=np.repeat(w, 16), minlength=256)
    return result


def tables(hist, bits):
    # Each nonzero prototype and its negation get equal treatment.
    candidates = np.array([x for x in range(128) if x & 15 != 8 and (x >= 16 or x < 8)])
    loss = np.minimum(dist[:, candidates], dist[:, candidates ^ 136])
    loss *= (hist / hist.sum())[:, None]
    chosen = [0]
    while len(chosen) < 2 ** (bits - 1):
        best = loss[:, chosen].min(axis=1)
        costs = np.minimum(best[:, None], loss).sum(axis=0)
        chosen.append(int(costs.argmin()))
    for _ in range(24):
        improved = False
        for i in range(1, len(chosen)):
            rest = chosen[:i] + chosen[i + 1 :]
            remaining = loss[:, rest].min(axis=1)
            costs = np.minimum(remaining[:, None], loss).sum(axis=0)
            j = int(costs.argmin())
            if costs[j] + 1e-14 < costs[chosen[i]]:
                improved = True
                chosen[i] = j
        if not improved:
            break
    codes = candidates[chosen]
    lut = np.stack([codes, codes ^ 136], axis=1).flatten()
    forward = np.empty(256, dtype=int)
    for x in range(128):
        d = dist[x, lut]
        # Among ties choose the code with less error in squared norm.
        ties = np.flatnonzero(d == d.min())
        best = ties[np.abs(dist[0, lut[ties]] - dist[0, x]).argmin()]
        forward[x] = best
        forward[x ^ 136] = best ^ 1
    decoded = lut[forward]
    if len(set(lut)) != len(lut) or not np.array_equal(decoded[decoded], decoded):
        raise ValueError("Unstable pair codebook")
    if not np.array_equal(points[decoded[idx ^ 136]], -points[decoded]):
        raise ValueError("Pair mapping violates sign symmetry")
    return dict(encoder=forward.tolist(), decoder=lut.tolist())


def score(weights, table):
    actual = np.array(table["decoder"])[table["encoder"]]
    power = weights @ dist[0]
    error = weights @ dist[idx, actual]
    return dict(
        rrmse=float(np.sqrt(error / power)),
        energy_ratio=float(weights @ dist[0, actual] / power),
        exact_pairs=float(weights @ (dist[idx, actual] == 0) / weights.sum()),
    )


def main():
    identity.check()
    train = [(x, (x * 61 + 81) % 384) for x in range(1, 40, 4)]
    valid = [(x, (x * 113 + 45) % 384) for x in (0, 4, 7, 11, 16, 20, 26, 30, 35, 39)]
    side = Sidecar()
    try:
        w_train = observe(side, train)
        w_valid = observe(side, valid)
    finally:
        side.close()
    result = dict(train=train, held_out=valid, profiles={})
    for bits in (4, 5, 6, 7):
        profile = []
        for i, name in enumerate(PROJECTIONS):
            table = tables(w_train[i], bits)
            held = score(w_valid[i], table)
            profile.append(dict(name=name, **table, test=held))
            print(bits / 2, name, held, flush=True)
        result["profiles"][bits] = profile
    (here / "tables.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
