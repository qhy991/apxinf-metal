#!/usr/bin/env python3
"""Run one measurement arm and record the conditions it was taken under.

Motivation (2026-11 retro): the most expensive wrong verdict of the week was a
"clean KEEP, 100 % code agreement" measured by a binary built from a checkout
that did not contain the feature under test -- the `APXINF_TTS_W8_*` variables
were no-ops, so both arms were BF16 (`docs/mario-opt/QWEN3-TTS-BASELINE.md`,
correction in commit `861acdad`). The same week decided a default on a load-cost
number taken while another campaign held the machine. Neither mistake is
statistical; both are missing provenance.

This wrapper does the mechanical part of `skills/perf-verdict-gate`:

  * records artifact identity -- git commit, dirty tree, binary hash, features
    and every `APXINF_*` variable in the environment;
  * records host state -- top CPU consumers and (on macOS) `vm_stat` swapouts,
    so a contaminated window is visible after the fact;
  * requires an actuation marker when asked (`--expect-log`), and fails the run
    when it is absent, so "the treatment did not engage" cannot be recorded as a
    result;
  * writes one JSON manifest per arm next to the run output, which is what a
    verdict block cites instead of an unsourced number.

It deliberately does not judge the numbers. Pairing, ordering and the verdict
itself stay human decisions (see the skill).

Usage:
  scripts/record_measurement.py --out devlocal/<feat>/results --label bf16 \\
      --expect-log "W8 decode copies" -- ./target/release/qwen3_tts_probe
  scripts/record_measurement.py --out /tmp/run --label smoke -- /bin/echo engaged

Exit status: 0 recorded, 3 actuation marker missing, other = the command's own
prioritised over the marker check only when the command failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def git(root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def artifact_identity(root: Path, binary: str | None) -> dict:
    identity: dict = {
        "commit": git(root, "rev-parse", "HEAD"),
        "subject": git(root, "log", "-1", "--pretty=%s"),
        "dirty": bool(git(root, "status", "--porcelain")),
        "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
    }
    if binary:
        path = Path(binary)
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            identity["binary"] = {
                "path": str(path),
                "sha256": digest,
                "mtime": datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc
                ).isoformat(timespec="seconds"),
            }
        else:
            identity["binary"] = {"path": str(path), "missing": True}
    return identity


def host_state() -> dict:
    state: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if shutil.which("ps"):
        try:
            result = subprocess.run(
                ["ps", "-Ao", "pid,pcpu,etime,comm"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            rows = []
            for line in result.stdout.splitlines()[1:]:
                parts = line.split(None, 3)
                if len(parts) != 4:
                    continue
                try:
                    cpu = float(parts[1])
                except ValueError:
                    continue
                rows.append({"pid": parts[0], "pcpu": cpu, "etime": parts[2], "comm": parts[3]})
            rows.sort(key=lambda row: row["pcpu"], reverse=True)
            state["top_cpu"] = rows[:5]
            state["busy_processes"] = [row["comm"] for row in rows[:5] if row["pcpu"] >= 20.0]
        except (OSError, subprocess.SubprocessError):
            state["top_cpu"] = None
    if sys.platform == "darwin" and shutil.which("vm_stat"):
        try:
            result = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=15)
            for line in result.stdout.splitlines():
                if "Swapouts" in line:
                    state["swapouts"] = line.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="directory for the JSON manifest")
    parser.add_argument("--label", required=True, help="arm name, e.g. bf16 / w8-predictor")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--binary", help="binary under test (hashed into the manifest)")
    parser.add_argument(
        "--expect-log",
        help="regex that must appear in the command output; proves the arm engaged",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("nothing to run; pass `-- <command>`")

    root = args.root.resolve()
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    wall = time.time() - started
    combined = result.stdout + result.stderr

    actuation: dict = {"requested": args.expect_log is not None}
    if args.expect_log:
        matched = re.search(args.expect_log, combined) is not None
        actuation.update({"pattern": args.expect_log, "matched": matched})

    manifest = {
        "label": args.label,
        "started_at": started_at,
        "wall_seconds": round(wall, 3),
        "command": command,
        "exit_code": result.returncode,
        "artifact": artifact_identity(root, args.binary),
        "env": {
            key: value for key, value in sorted(os.environ.items()) if key.startswith("APXINF_")
        },
        "host": host_state(),
        "actuation": actuation,
        "stdout_tail": result.stdout[-4000:],
        "stderr_tail": result.stderr[-4000:],
    }
    path = out / f"{args.label}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"recorded {args.label}: exit={result.returncode} wall={wall:.3f}s -> {path}")
    if manifest["artifact"]["dirty"]:
        print("warning: tree is dirty; the run is not reproducible from the commit alone")
    busy = manifest["host"].get("busy_processes") or []
    if busy:
        print(f"warning: host is busy ({', '.join(busy)} >= 20% CPU); label the run contaminated")
    if args.expect_log and not actuation["matched"]:
        print(
            f"actuation check FAILED: {args.expect_log!r} never appeared in the output; "
            "the treatment probably did not engage -- this run is not an arm",
            file=sys.stderr,
        )
        return 3
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
