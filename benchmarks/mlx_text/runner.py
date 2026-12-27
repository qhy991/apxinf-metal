"""Single-request MLX text decoding. Only the weights persist across requests."""

import json
import sys
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn

from policy import predict, repeated_tail, verify
from profiles import PROFILES, checkpoint, sha256


def open_model(root, name):
    _, digest = checkpoint(root, name)
    profile = PROFILES[name]
    liquid = profile.family == "lfm3"
    mx.set_cache_limit((128 if liquid else 192) << 20)
    mx.set_memory_limit((8 if liquid else 9) << 30)
    if liquid:
        from mlx_vlm.utils import load_model
        from transformers import PreTrainedTokenizerFast

        start = perf_counter()
        tok = PreTrainedTokenizerFast.from_pretrained(root, local_files_only=True)
        tok.chat_template = (root / "chat_template.jinja").read_text()
        model = load_model(root, trust_remote_code=False)
    else:
        from mlx_lm import load

        start = perf_counter()
        model, tok = load(
            root, tokenizer_config={"trust_remote_code": False}, trust_remote_code=False
        )
    mx.eval(model.parameters())
    elapsed = perf_counter() - start
    layers = [m for m in model.modules() if isinstance(m, nn.QuantizedLinear)]
    if len(layers) != profile.quantized_linears or any(
        m.bits != profile.bits or m.group_size != 64 for m in layers
    ):
        raise ValueError("Wrong number or format of quantized projections")
    if profile.bits == 16 and any(
        isinstance(m, nn.Linear) and m.weight.dtype != mx.bfloat16
        for m in model.modules()
    ):
        raise ValueError("Expected BF16 projections")
    print(
        f"PROFILE={name} BITS={profile.bits} QUANT_LINEAR={len(layers)}",
        file=sys.stderr,
        flush=True,
    )
    identity = dict(
        profile=name,
        bits=profile.bits,
        config_sha=digest,
        quantized_projections=len(layers),
        load_s=elapsed,
    )
    return model, tok, identity


def liquid_tokens(model, data, limit):
    cache = model.make_cache()

    def project(ids):
        scores = model(ids, cache=cache).logits
        return mx.argmax(scores[:, -1, :], axis=-1)[:, None]

    token = project(data[None, :])
    mx.async_eval(token)
    for i in range(limit):
        if i + 1 < limit:
            upcoming = project(token)
            mx.async_eval(upcoming)
        yield token.item()
        if i + 1 < limit:
            token = upcoming


def greedy_tokens(model, data, limit, liquid):
    if liquid:
        yield from liquid_tokens(model, data, limit)
    else:
        from mlx_lm.generate import generate_step

        for token, _ in generate_step(prompt=data, model=model, max_tokens=limit):
            yield token


def lookup_tokens(model, data, limit, depth, stop, counters):
    from mlx_lm.models.cache import (
        make_prompt_cache,
        can_trim_prompt_cache,
        trim_prompt_cache,
    )

    cache = make_prompt_cache(model)
    if not can_trim_prompt_cache(cache):
        raise ValueError("This model cannot roll back the cache")
    first = mx.argmax(model(data[None, :], cache=cache)[0, -1]).item()
    history = [first]
    yield first
    while len(history) < limit and history[-1] not in stop:
        draft = predict(history, min(depth, limit - len(history) - 1))
        block = mx.array([[history[-1], *draft]], mx.int32)
        scores = model(block, cache=cache)
        winners = mx.argmax(scores[0], axis=-1).tolist()
        del scores
        kept, hits, extra = verify(draft, winners, stop)
        if extra and trim_prompt_cache(cache, extra) != extra:
            raise RuntimeError("Incomplete rollback")
        history.extend(kept)
        if any(c.offset != data.size + len(history) - 1 for c in cache):
            raise RuntimeError("Unexpected KV offset")
        counters["proposed"] += len(draft)
        counters["matched"] += hits
        counters["cycles"] += 1
        yield from kept


def infer(model, tok, meta, prompt, limit, *, depth=0, stop_loops=False):
    ids = tok.apply_chat_template(
        [dict(role="user", content=prompt)],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if not 1 <= len(ids) <= 4096:
        raise ValueError("Use 1 to 4096 input tokens")
    liquid = PROFILES[meta["profile"]].family == "lfm3"
    stop = {tok.eos_token_id} if liquid else set(tok.eos_token_ids)
    if not stop or None in stop:
        raise ValueError("Missing stop token")
    data = mx.array(ids, mx.int32)
    mx.eval(data)
    output = []
    period = 0
    counters = dict(proposed=0, matched=0, cycles=0)
    stream = (
        lookup_tokens(model, data, limit, depth, stop, counters)
        if depth
        else greedy_tokens(model, data, limit, liquid)
    )
    start = perf_counter()
    for token in stream:
        output.append(token)
        if len(output) == 1:
            first = perf_counter()
        if token in stop:
            break
        if stop_loops:
            period = repeated_tail(output)
            if period:
                break
    end = perf_counter()
    stream.close()
    mx.synchronize()
    if not output:
        raise RuntimeError("No tokens from model")
    if not depth:
        counters["cycles"] = len(output) - 1
    text = tok.decode(output, skip_special_tokens=True)
    stats = dict(
        **meta,
        **counters,
        prompt_tokens=len(ids),
        output_tokens=len(output),
        stop=output[-1] in stop,
        draft_depth=depth,
        repeat_period=period,
        first_s=first - start,
        decode_s=end - first,
        tok_s=(len(output) - 1) / (end - first) if len(output) > 1 else None,
        total_s=end - start,
        peak_gib=mx.get_peak_memory() / 2**30,
        token_sha=sha256(json.dumps(output).encode()),
        text_sha=sha256(text.encode()),
        prompt_sha=sha256(prompt.encode()),
    )
    return text, stats, output
