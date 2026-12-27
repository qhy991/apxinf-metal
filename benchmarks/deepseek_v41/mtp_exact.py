"""Share offloaded weights across serial-equivalent rows of a verification block."""

import numpy as np
import mlx.core as mx
import mlx.nn as nn


class SoloEngram(nn.Module):
    def __init__(self, module, bank):
        super().__init__()
        self.module = module
        self.bank = bank

    @property
    def embed(self):
        return self.module.embed

    def __call__(self, h, ids, image_mask=None, verify=False):
        if not self.bank.verifying or h.shape[1] == 1:
            return self.module(h, ids, image_mask)
        if image_mask is not None:
            raise ValueError("Text only")
        return mx.concatenate(
            [
                self.module(h[:, i : i + 1], ids[:, i : i + 1])
                for i in range(h.shape[1])
            ],
            axis=1,
        )


class Transaction:
    def __init__(self, bank, hasher):
        self.bank = bank
        self.hasher = hasher

    def begin(self, inputs, cache):
        self.bank.verifying = True
        self.start = cache[0].size()
        self.history = cache[0][6]
        self.inputs = inputs
        self.share = [{} for _ in inputs]
        self.states = []

    def settle(self, cache, count):
        if not 1 <= count <= len(self.inputs) or len(cache) != len(self.states):
            raise ValueError("Incomplete verification block")
        if count < len(self.inputs):
            _, history = self.hasher(
                np.asarray([self.inputs[:count]], dtype=np.int32), self.history
            )
            offset = mx.array([self.start + count], mx.int32)
            for item, versions in zip(cache, self.states):
                if item.left_padding is not None or item.lengths is not None:
                    raise ValueError("Padded transaction")
                item.cache = versions[count - 1]
                item[0] = offset
            cache[0][6] = mx.array(history, mx.int64)
            mx.eval([x.state for x in cache])
        self.share.clear()
        self.states.clear()
