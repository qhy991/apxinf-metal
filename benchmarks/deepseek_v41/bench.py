"""One request per process. Use a local checkpoint and a separate writable cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

SOURCE = Path(__file__).resolve().parent
LOCAL = SOURCE.parents[1] / "devlocal/ds41-pair-cache"
REVISION = "dca25f1d6b5a893ea03c25af6f0dd971508b0a38"


def build():
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        raise RuntimeError("Use an Apple silicon Mac")
    folder = LOCAL / "native"
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in [("scale.c", "scale"), ("pairs.c", "pairs")]:
        dst = folder / f"lib{name}.dylib"
        tmp = dst.with_suffix(f".{os.getpid()}.dylib")
        try:
            subprocess.run(
                [
                    "xcrun",
                    "clang",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O3",
                    "-mcpu=native",
                    "-dynamiclib",
                    str(SOURCE / source),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)


def parse():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("build")
    prepare = actions.add_parser("prepare")
    run = actions.add_parser("run")
    verify = actions.add_parser("verify")
    for sub in (prepare, run, verify):
        sub.add_argument("--model", required=True, type=Path)
        sub.add_argument("--cache", type=Path, default=LOCAL / "cache")
    run.add_argument("--omlx", type=Path, required=True)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--bits", choices=["4", "3.5", "3"], required=True)
    run.add_argument("--tokens", type=int, default=3072)
    run.add_argument("--prompt", help="Use a custom prompt instead of the pelican task")
    run.add_argument("--low-memory", action="store_true")
    args = cli.parse_args()
    if args.action == "run" and (
        not 1 <= args.tokens <= 3072
        or (args.prompt is not None and not args.prompt.strip())
    ):
        cli.error("Use 1 to 3072 output tokens and a nonempty prompt")
    return args


def main():
    args = parse()
    if args.action == "build":
        build()
        return
    os.environ["DS41_MODEL"] = str(args.model.resolve(strict=True))
    os.environ["DS41_CACHE"] = str(args.cache.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.action == "prepare":
        build()
        from prepare import stage

        stage()
        return

    import identity

    identity.check()
    ready = json.loads((identity.ROOT / "ready.json").read_text())
    digest = hashlib.sha256((identity.ROOT / "tables.json").read_bytes()).hexdigest()
    if ready != dict(table_sha256=digest, format=1):
        raise ValueError("Unexpected calibration data")
    if args.action == "verify":
        from verify_cache import verify

        verify()
        return
    repo = args.omlx.resolve(strict=True)
    git = ["git", "-C", str(repo)]
    if (
        subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        != REVISION
    ):
        raise ValueError(f"Use oMLX commit {REVISION}")
    subprocess.run(git + ["diff", "--exit-code", "HEAD", "--", "omlx"], check=True)
    sys.path.insert(1, str(repo))
    from omlx.patches import deepseek_v41

    if not Path(deepseek_v41.__file__).resolve().is_relative_to(repo / "omlx"):
        raise ImportError("The oMLX import does not match the specified checkout")
    from generate import run

    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
