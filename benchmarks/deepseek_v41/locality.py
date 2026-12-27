"""Select the resident working set and next-layer reads from completed sweeps."""

from collections import Counter
from heapq import nlargest


class History:
    def __init__(self, rows=72, ahead=3, threshold=0.55):
        if not (0 <= rows <= 112 and 0 <= ahead <= 8 and 0 <= threshold <= 1):
            raise ValueError("Invalid residency or prefetch configuration")
        self.rows = rows
        self.ahead = ahead
        self.threshold = threshold
        self.uses = Counter()
        self.eligible = set()
        self.steps = 0
        self.total = 0.0

    def begin(self, resident):
        self.steps += 1
        if self.steps > 1:
            self.total = self.total * 0.95 + 1
        if self.steps >= 4 and self.rows and (self.steps < 13 or self.steps % 4 == 0):
            # A small advantage for current residents limits replacements.
            self.eligible = set(
                nlargest(
                    self.rows,
                    self.uses,
                    key=lambda k: self.uses[k] + 0.055 * self.total * (k in resident),
                )
            )
        self.uses = Counter({k: v * 0.95 for k, v in self.uses.items() if v > 0.09})
        self.total_now = self.total * 0.95

    def observed(self, keys):
        self.uses.update(keys)

    def predict(self, layer, slots, resident):
        if not self.ahead or self.steps < 5 or layer >= 40:
            return []
        cutoff = self.total_now * self.threshold
        options = ((layer, i) for i in range(384))
        ranked = (
            k
            for k in options
            if k in slots and k not in resident and self.uses[k] >= cutoff
        )
        return nlargest(self.ahead, ranked, key=self.uses.__getitem__)
