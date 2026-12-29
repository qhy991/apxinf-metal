"""Prepare local MLX text weights, run a request, or retain weights across requests."""

import argparse
import json
import os
from pathlib import Path
import sys

from profiles import PROFILES

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "deepseek_v41/prompt.txt"


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "session"):
        sub = commands.add_parser(action)
        choices = [
            key for key, p in PROFILES.items() if action != "prepare" or p.source_dtype
        ]
        sub.add_argument("profile", choices=choices)
        sub.add_argument("--model", required=True, type=Path)
        if action != "session":
            sub.add_argument("--output", required=True, type=Path)
        if action == "prepare":
            continue
        sub.add_argument("--tokens", type=int)
        sub.add_argument(
            "--stop-loops", action="store_true", help="Abort on long exact repetitions"
        )
        if action == "run":
            task = sub.add_mutually_exclusive_group()
            task.add_argument(
                "--prompt", help="Use a custom prompt instead of the pelican task"
            )
            task.add_argument(
                "--prefix",
                action="store_true",
                help="Measure only the first 128 pelican tokens",
            )
            sub.add_argument(
                "--check", action="store_true", help="Record an arithmetic warmup"
            )
            sub.add_argument(
                "--lookup",
                type=int,
                default=0,
                choices=range(9),
                help="Experimental suffix proposal depth",
            )
    a = cli.parse_args(argv)
    if a.action == "prepare":
        return a
    if a.action == "run":
        if a.lookup and (
            a.stop_loops or PROFILES[a.profile].family in ("lfm3", "qwen3_5")
        ):
            cli.error("Lookup requires a trimmable cache and disabled loop detection")
        if a.prompt is not None and not a.prompt.strip():
            cli.error("Empty prompt")
        if a.prefix:
            if a.tokens is not None:
                cli.error("--prefix sets the token limit")
            a.tokens = 128
        elif a.prompt is None and a.tokens is None:
            a.tokens = 3072
    if a.tokens is None:
        a.tokens = 256
    if not 1 <= a.tokens <= 3072:
        cli.error("Use 1 to 3072 output tokens")
    return a


def save_result(folder, task, text, tokens, stats):
    output = folder / "output.txt"
    output.write_text(text, encoding="utf-8")
    (folder / "tokens.json").write_text(json.dumps(tokens))
    stats["task"] = task
    reason = None
    if task == "pelican":
        sys.path.insert(0, str(ROOT / "serving"))
        from claude_code_tasks import check_pelican_svg

        valid, error = check_pelican_svg(output)
        stats.update(svg=valid, svg_error=error)
        if valid and stats["stop"] and not stats["repeat_period"]:
            (folder / "pelican.svg").write_bytes(output.read_bytes())
        else:
            reason = error or "Missing stop token"
    if task == "prefix" and len(tokens) != 128:
        reason = "Short prefix"
    if stats["repeat_period"]:
        reason = "Repeated output"
    stats["failure"] = reason
    (folder / "metrics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    )
    return reason


def session(model, tokenizer, meta, args):
    from runner import infer

    print("One independent prompt per line. Type /exit to finish.", file=sys.stderr)
    for line in sys.stdin:
        prompt = line.strip()
        if prompt == "/exit":
            break
        if not prompt:
            continue
        try:
            text, stats, _ = infer(
                model, tokenizer, meta, prompt, args.tokens, stop_loops=args.stop_loops
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            continue
        print(text, flush=True)
        print(json.dumps(stats), file=sys.stderr, flush=True)


def main():
    args = parse()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    root = args.model.resolve(strict=True)
    if args.action == "prepare":
        from pack import prepare

        prepare(args.profile, root, args.output)
        return

    from runner import infer, open_model

    if args.action == "run":
        if args.output.resolve().is_relative_to(root):
            raise ValueError("Choose an output outside the model directory")
        args.output.mkdir(parents=True, exist_ok=False)
    model, tok, meta = open_model(root, args.profile)
    if args.action == "session":
        session(model, tok, meta, args)
        return
    if args.check:
        answer, warm, _ = infer(
            model,
            tok,
            meta,
            "只输出一个阿拉伯数字，三加四等于几？",
            32,
            depth=args.lookup,
        )
        meta["arithmetic_ok"] = answer.strip() == "7" and warm["stop"]
        (args.output / "arithmetic.txt").write_text(answer, encoding="utf-8")
    prompt = args.prompt if args.prompt is not None else PROMPT.read_text().strip()
    task = (
        "custom" if args.prompt is not None else "prefix" if args.prefix else "pelican"
    )
    text, stats, tokens = infer(
        model,
        tok,
        meta,
        prompt,
        args.tokens,
        depth=args.lookup,
        stop_loops=args.stop_loops,
    )
    reason = save_result(args.output, task, text, tokens, stats)
    print(text, flush=True)
    print(json.dumps(stats), file=sys.stderr)
    if reason:
        raise SystemExit(reason)


if __name__ == "__main__":
    main()
