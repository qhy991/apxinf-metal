"""Estimate reuse once per verification and charge one write per admitted expert."""

from collections import Counter
from heapq import nsmallest, nlargest


class Planner:
    def __init__(
        self, capacity, *, prompt_share=0.62, decay=0.969, budget=1.55, margin=1.6
    ):
        if (
            capacity < 0
            or not 0 <= prompt_share <= 1
            or not 0 < decay < 1
            or budget < 1
        ):
            raise ValueError("Invalid cache configuration")
        self.capacity = capacity
        self.prompt_share = prompt_share
        self.decay = decay
        self.maximum = int(capacity * budget)
        self.margin = margin
        self.hist = Counter()
        self.writes = self.decode = self.prefill = 0
        self.age = {}
        self.allowed = self.epoch = 0

    def tick(self, decode, slots):
        self.epoch += 1
        if decode:
            self.decode += 1
            d = self.decode
            if d == 1:
                self.hist = Counter(
                    {k: min(0.93, v * 0.38) for k, v in self.hist.items()}
                )
            else:
                self.hist = Counter(
                    {k: v * self.decay for k, v in self.hist.items() if v > 0.09}
                )
            # Provide capacity for the new domain. Pace later replacements.
            self.allowed = min(self.maximum, int(1.23 * self.capacity) + d * 5)
        else:
            self.prefill += 1
            self.hist = Counter({k: v * 0.89 for k, v in self.hist.items() if v > 0.22})
            self.allowed = min(
                int(self.capacity * self.prompt_share), 580 + 360 * (self.prefill - 1)
            )
        self.victims = []
        self.preferred = None
        if decode and self.writes < self.allowed and len(slots) >= self.capacity:
            credit = min(64, self.allowed - self.writes)
            candidates = (k for k in self.hist if k not in slots)
            self.preferred = set(
                nlargest(credit * 3 + 12, candidates, key=self.hist.__getitem__)
            )
            self.victims = nsmallest(
                min(68, self.allowed - self.writes + 8),
                slots,
                key=self.hist.__getitem__,
            )[::-1]

    def decide(self, keys, counts, slots):
        for k in keys:
            self.age[k] = self.epoch
            # Several positions in one verification share one expert read.
            self.hist[k] += (
                1 + 0.12 * (min(counts[k], 4) - 1) if self.decode else counts[k]
            )
        credit = self.allowed - self.writes
        if credit <= 0 or not self.capacity:
            return []
        threshold = 1.44 if self.decode else 1.9
        ranked = sorted(
            (
                k
                for k in keys
                if k not in slots
                and self.hist[k] >= threshold
                and (self.preferred is None or k in self.preferred)
            ),
            key=self.hist.__getitem__,
            reverse=True,
        )
        result = []
        for k in ranked[: min(credit, 10 if self.decode else 15)]:
            if len(slots) + len(result) < self.capacity:
                slot = len(slots) + len(result)
            else:
                while self.victims and self.age[self.victims[-1]] == self.epoch:
                    self.victims.pop()
                if (
                    not self.victims
                    or self.hist[k] < self.hist[self.victims[-1]] + self.margin
                ):
                    break
                slot = slots.pop(self.victims.pop())
            result.append((k, slot))
        self.writes += len(result)
        return result
