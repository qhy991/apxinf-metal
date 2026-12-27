"""Suspend same-thread verifier rows at the gate and fetch their union once."""

from greenlet import getcurrent, greenlet
import numpy as np
import mlx.core as mx

from mtp_exact import SoloEngram


def stream_groups(r, tx, base):
    class Gather(r.Routed):
        def __call__(
            self,
            x,
            indices,
            weights=None,
            sorted_indices=False,
            *,
            input_quantized=False,
        ):
            if not tx.bank.verifying:
                return super().__call__(
                    x, indices, weights, sorted_indices, input_quantized=input_quantized
                )
            request = np.asarray(indices).reshape(-1)
            if request.shape != (6,) or sorted_indices:
                raise ValueError("Expected one token per gate")
            expert, mapping = getcurrent().parent.switch(request.copy())
            ix = mx.array(mapping.reshape(indices.shape), dtype=indices.dtype)
            return expert(x, ix, weights, input_quantized=input_quantized)

        def resolve(self, layer, requests):
            batch = np.stack(requests)
            if np.any(batch >= 384):
                raise ValueError("Invalid routed expert")
            ids, back = np.unique(batch.reshape(-1), return_inverse=True)
            prepared = tx.bank.fetch(layer, self.fields, ids, batch.reshape(-1))
            part = r.language.Expert(r.cfg, True)
            r.install(part, self.prefix, self.fields, prepared=prepared)
            r.routes.append(batch.tolist())
            r.record("block_reused_rows", batch.size - len(ids))
            return part, back.reshape(batch.shape)

    class Coalesced(base):
        def __call__(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
            if not tx.bank.verifying:
                return super().__call__(
                    h, pre, cache, shared, start, image_mask, ced_tail=ced_tail
                )
            if (
                len(tx.share) != h.shape[1]
                or image_mask is not None
                or ced_tail is not None
                or self.i != len(tx.states)
                or start != tx.start
            ):
                raise ValueError("Invalid serial verifier state")
            if self.i % 5 == 0:
                r.log("verify", self.i)
            task = r.pending.pop(self.i, None)
            for ix in range(self.i + 1, min(r.cfg.n_layers, self.i + r.AHEAD + 1)):
                if ix not in r.pending:
                    fields = [
                        key for key in r.model.layers[ix].fields if key not in r.compact
                    ]
                    r.pending[ix] = r.prefetch.submit(r.stage, fields)
            tic = r.clock()
            unit = r.language.Block(r.cfg, self.i)
            unit.ffn.experts = self.routes
            r.install(
                unit, self.prefix, self.fields, prepared=task.result() if task else None
            )
            unit.eval()
            r.record("dense_prepare_s", r.clock() - tic)
            snapshots = []
            tx.states.append(snapshots)
            paused = []
            routed = []
            for pos, memo in enumerate(tx.share):
                call = greenlet(unit)
                task_input = (
                    mx.contiguous(h[:, pos : pos + 1]),
                    mx.contiguous(pre[:, pos : pos + 1]),
                    cache,
                    memo,
                    start + pos,
                    None,
                )
                row = call.switch(*task_input)
                if call.dead:
                    raise RuntimeError("Missing expert gate")
                paused.append(call)
                routed.append(row)
                if pos + 1 < len(tx.share):
                    snapshots.append(list(cache.cache))
            block, ix = self.routes.resolve(self.i, routed)
            results = []
            for call, ids in zip(paused, ix, strict=True):
                results.append(call.switch((block, ids)))
                if not call.dead:
                    raise RuntimeError("More than one gate per row")
            combined = tuple(mx.concatenate(c, axis=1) for c in zip(*results))
            mx.eval(*combined)
            return combined

    for i, b in enumerate(r.model.layers):
        unit = Coalesced(i, b)
        unit.routes = Gather(unit.prefix + "ffn.experts.")
        if "engram" in unit:
            unit.engram = SoloEngram(unit.engram, tx.bank)
        yield unit
