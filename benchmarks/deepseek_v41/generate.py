"""One local DeepSeek request with the checkpoint's DSpark proposal stages."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
import sys
from time import perf_counter as now

import numpy as np
import mlx.core as mx
from transformers import PreTrainedTokenizerFast
from omlx.patches.deepseek_v41 import encoding
from mtp_policy import commit, width
from mtp_store import DrafterCache
from mtp_exact import Transaction
from mtp_group import stream_groups
from bank import PairBank
from lean import Factors
import runtime as r

DEPTH = 5
CUTOFF = 0.6


class VerifyBlock(r.StreamBlock):
    # Offloaded expert arrays do not expose a resident fused projection.
    _fused_decode_ok = False


class DraftRows(r.Routed):
    def __call__(
        self, x, indices, weights=None, sorted_indices=False, *, input_quantized=False
    ):
        rows, back = np.unique(np.asarray(indices), return_inverse=True)
        if not len(rows) or rows[-1] >= 128 or rows[0] < 0:
            raise ValueError("draft route")
        part = r.language.Expert(r.cfg, True)
        index = int(self.prefix.split(".")[2])
        begin = now()
        prepared = r.draft_bank.read(index, self.fields, rows)
        r.record("expert_s", now() - begin)
        r.install(part, self.prefix, self.fields, prepared=prepared)
        mapping = mx.array(back.reshape(indices.shape), dtype=indices.dtype)
        y = part(
            x,
            mapping,
            weights,
            sorted_indices=sorted_indices,
            input_quantized=input_quantized,
        )
        mx.eval(y)
        return y


def install_head(model):
    totals = 0
    for i, stage in enumerate(model.mtp):
        prefix = f"language_model.mtp.{i}."
        stage.ffn.experts = DraftRows(prefix + "ffn.experts.")
        meta = {
            k: t
            for k, t in r.layout.items()
            if k.startswith(prefix) and ".experts." not in k
        }
        arrays = {}
        for k, t in meta.items():
            dest = np.empty(t["shape"], dtype=r.types[t["dtype"]])
            if (
                dest.nbytes != t["length"]
                or os.preadv(r.fd(t["file"]), [dest], t["start"]) != dest.nbytes
            ):
                raise IOError(k)
            arrays[k] = dest
            totals += dest.nbytes
        r.install(stage, prefix, list(meta), prepared=arrays)
        if arrays:
            raise ValueError("Unused DSpark tensors")
    return totals


def prepare():
    if (
        not r.fmt["preserve_mtp"]
        or r.cfg.dspark_block_size != 5
        or r.cfg.n_mtp_layers != 3
    ):
        raise ValueError("Unexpected DSpark configuration")
    r.cfg.preserve_mtp = True
    r.tok = PreTrainedTokenizerFast.from_pretrained(r.path, local_files_only=True)
    m = r.language.LanguageModel(r.cfg)
    r.model = m
    mapping, _ = r.language.build_compressed_token_map(r.tok)
    txn = Transaction(r.bank, r.language.NgramHash(r.cfg, mapping))
    m.layers = list(stream_groups(r, txn, VerifyBlock))
    m.embed = r.Embedding()
    m.norm.weight = r.tensor("language_model.norm.weight")
    m.head.weight = r.tensor("language_model.head.weight")
    m.set_token_map(mapping)
    m.configure_mtp(True, DEPTH)
    loaded = install_head(m)
    m.eval()
    r.log("draft_nonexpert_bytes", loaded, "layers", len(m.mtp))
    return m, txn


def take_metrics():
    stats = dict(r.metrics)
    r.metrics.clear()
    return stats


def validate_offsets(cache, expected):
    offsets = {x.size() for x in cache}
    if offsets != {expected}:
        raise RuntimeError((offsets, expected))


def propose(m, context, anchor, hidden):
    # The public proposal call expects the final committed state. Append earlier
    # committed positions once, including the prompt on the initial cycle.
    if hidden.shape[1] > 1:
        m.dspark_append_context(hidden[:, :-1], context)
    if not context[0].offset:
        raise ValueError("Missing DSpark prefix")
    result = m.forward_spec(
        mx.array([[anchor]], mx.int32), hidden[:, -1:], context, temperature=0.0
    )
    block, scores, logits = result
    predictions = block[0].tolist()
    if predictions[0] != anchor or len(predictions) != 6:
        raise ValueError("Bad proposal")
    confidence = mx.sigmoid(logits.astype(mx.float32))[0].tolist()
    probs = mx.max(mx.softmax(scores.astype(mx.float32), axis=-1), axis=-1)[0].tolist()
    if not mx.isfinite(scores).all().item():
        raise ValueError("Non-finite draft scores")
    return predictions[1:], confidence, probs


def generate(m, bank, stream, txn, prompt, limit):
    encoded = encoding.encode_messages([dict(role="user", content=prompt)], "chat")
    ids = encoding.tokenize_prompt(encoded, r.tok)
    if not 2 <= len(ids) <= 256:
        raise ValueError("Invalid input length")
    r.log("input", ids)
    cache = m.make_cache()
    context = m.make_mtp_cache()
    start = now()
    taps = []
    for offset in range(0, len(ids), 16):
        chunk = ids[offset : offset + 16]
        r.compact_ready = offset + len(chunk) == len(ids) and len(chunk) <= 9
        scores, hidden = m(mx.array([chunk], mx.int32), cache=cache, return_hidden=True)
        mx.eval(scores, hidden)
        taps.append(hidden)
        r.log("prefill", offset + len(chunk), "of", len(ids), now() - start)
    seed = scores[0, -1]
    if not mx.isfinite(seed).all().item():
        raise ValueError("Invalid prefill logits")
    result = [mx.argmax(seed).item()]
    hidden = mx.concatenate(taps, axis=1)
    mx.eval(hidden)
    del taps, scores, seed
    elapsed = now() - start
    validate_offsets(cache, len(ids))
    print(
        json.dumps(
            dict(
                phase="prefill",
                elapsed=elapsed,
                out=result,
                prompt_tokens=len(ids),
                target=take_metrics(),
                routes=r.routes,
            )
        ),
        file=stream,
        flush=True,
    )
    r.routes.clear()
    r.log("first", result[0], elapsed)
    count = len(ids)
    bank.verifying = True
    r.compact_ready = True
    while result[-1] != 1 and len(result) < limit:
        tick = now()
        proposed, confidence, prob = propose(m, context, result[-1], hidden)
        if {c.offset for c in context} != {count}:
            raise RuntimeError("Draft context drift")
        draft = take_metrics()
        left = limit - len(result)
        n = width(confidence, DEPTH, left, CUTOFF)
        candidates = proposed[:n]
        if 1 in candidates:
            candidates = candidates[: candidates.index(1) + 1]
        n = len(candidates)
        block = [result[-1], *candidates]
        verify_start = now()
        txn.begin(block, cache)
        scores, h = m(
            mx.array([block], mx.int32),
            cache=cache,
            return_hidden=True,
            n_confirmed=0,
        )
        mx.eval(scores, h)
        if not mx.isfinite(scores).all().item():
            raise ValueError("Invalid target logits")
        winners = mx.argmax(scores[0], axis=-1).tolist()
        end = now()
        kept = commit(candidates, winners, left)
        txn.settle(cache, len(kept))
        count += len(kept)
        validate_offsets(cache, count)
        hidden = h[:, : len(kept)]
        mx.eval(hidden)
        result.extend(kept)
        elapsed = now() - start
        report = dict(
            phase="decode",
            elapsed=elapsed,
            out=kept,
            proposed=proposed,
            candidates=candidates,
            winners=winners,
            accepted=len(kept) - 1,
            confidence=confidence,
            prob=prob,
            cache_offset=count,
            draft_s=verify_start - tick,
            verify_s=end - verify_start,
            commit_s=now() - end,
            draft=draft,
            target=take_metrics(),
            routes=r.routes,
        )
        print(json.dumps(report), file=stream, flush=True)
        r.routes.clear()
        r.log(
            "commit", len(result), len(kept) - 1, "of", n, "elapsed", round(elapsed, 3)
        )
        del scores, h
    return result


def run(args):
    prompt = args.prompt or Path(__file__).with_name("prompt.txt").read_text().strip()
    trace = args.output / "steps.jsonl"
    with ExitStack() as stack:
        stream = stack.enter_context(trace.open("x"))
        if args.low_memory:
            factors = Factors(r)
            stack.callback(factors.close)
            factors.attach()
        r.bank = PairBank(r, args.bits, args.low_memory)
        stack.callback(r.bank.close)
        r.draft_bank = DrafterCache(r, 96)
        stack.callback(r.draft_bank.close)
        stack.callback(r.nvme.shutdown)
        stack.callback(r.prefetch.shutdown)
        stack.callback(r.pool.shutdown)
        model, txn = prepare()
        for layer in model.layers:
            if "engram" in layer:
                stack.callback(layer.engram.embed.close)
        r.log("profile", args.bits, "slots", r.bank.capacity, "stride", r.bank.stride)
        tokens = generate(model, r.bank, stream, txn, prompt, args.tokens)
        output = r.tok.decode(tokens, skip_special_tokens=True)
    for fd in r.descriptors:
        os.close(fd)
    dest = args.output / "output.txt"
    dest.write_text(output)
    valid = None
    reason = None
    if args.prompt is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serving"))
        from claude_code_tasks import check_pelican_svg

        valid, reason = check_pelican_svg(dest)
        if valid:
            (args.output / "pelican.svg").write_text(output)
    from measurements import summarize

    data = summarize(trace, tokens, float(args.bits), r.bank.capacity)
    data.update(
        svg_valid=valid,
        svg_error=reason,
        low_memory=args.low_memory,
        peak_mlx_bytes=mx.get_peak_memory(),
        prompt=prompt,
    )
    (args.output / "metrics.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(data, ensure_ascii=False))
    if valid is False or (args.prompt is None and tokens[-1] != 1):
        raise SystemExit("Incomplete pelican task. Inspect output.txt and steps.jsonl.")
