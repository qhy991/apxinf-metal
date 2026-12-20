#!/usr/bin/env python3
"""Check native MLX feature gates and consistent cfg attributes within module families."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

STRICT_LIB = Path("crates/apxinf-mlx/src/lib.rs")
STRICT_GATE_TOKENS = ('feature = "native"', 'target_os = "macos"', 'target_arch = "aarch64"')

UNIFORM_EXEMPT = {
    ("apxinf-model", "cuda_cosmos_policy"):
        "CosmosPolicyConfig is portable. The family gates its CUDA backend internally.",
}

DECLARATION = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(mod|use)\s+([A-Za-z_][A-Za-z0-9_]*)")
ATTRIBUTE = re.compile(r"^#!?\[")


def top_level_declarations(path: Path) -> list[tuple[int, str, str, str]]:
    """Return (line number, kind, name, gate text) for top-level mod/use lines."""
    lines = path.read_text(errors="replace").splitlines()
    result: list[tuple[int, str, str, str]] = []
    for index, line in enumerate(lines):
        match = DECLARATION.match(line)
        if not match:
            continue
        attributes = []
        for cursor in range(index - 1, -1, -1):
            text = lines[cursor].strip()
            if ATTRIBUTE.match(text):
                attributes.append(text)
            elif text and not text.startswith("//"):
                break
        gate = " ".join(reversed(attributes))
        result.append((index + 1, match.group(1), match.group(2), normalize(gate)))
    return result


def normalize(gate: str) -> str:
    return re.sub(r"\s+", " ", gate).strip()


def check_strict(root: Path, failures: list[str]) -> int:
    path = root / STRICT_LIB
    if not path.is_file():
        failures.append(f"{STRICT_LIB}: missing (the native-gate list moved; update this script)")
        return 0
    checked = 0
    for line_number, kind, name, gate in top_level_declarations(path):
        checked += 1
        if kind == "mod" and name == "signpost":
            if gate != '#[cfg(feature = "signpost")]':
                failures.append(f"{STRICT_LIB}:{line_number}: signpost needs its own feature gate")
            continue
        missing = [token for token in STRICT_GATE_TOKENS if token not in gate]
        if missing:
            failures.append(
                f"{STRICT_LIB.as_posix()}:{line_number}: `{name}` is declared without "
                f"{missing}; every sibling carries `#[cfg(all(feature = \"native\", "
                "target_os = \"macos\", target_arch = \"aarch64\"))]` (see 73a60edf)"
            )
    return checked


def check_uniformity(root: Path, failures: list[str]) -> int:
    checked = 0
    for path in sorted(root.glob("crates/*/src/lib.rs")):
        crate = path.parent.parent.name
        groups: dict[str, list[tuple[int, str, str]]] = {}
        for line_number, kind, name, gate in top_level_declarations(path):
            if kind != "mod":
                continue
            prefix = name.partition("_")[0]
            groups.setdefault(prefix, []).append((line_number, name, gate))
        for prefix, members in groups.items():
            if len(members) < 2:
                continue
            gates = {gate for _line, _name, gate in members if gate}
            if len(gates) != 1:
                continue  # no consensus to enforce (or already inconsistent)
            expected = gates.pop()
            checked += 1
            for line_number, name, gate in members:
                if gate == expected or (crate, name) in UNIFORM_EXEMPT:
                    continue
                relative = path.relative_to(root).as_posix()
                failures.append(
                    f"{relative}:{line_number}: `{name}` has gate {gate or '<none>'} "
                    f"but its `{prefix}_*` siblings all have `{expected}`"
                )
    return checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()

    failures: list[str] = []
    strict = check_strict(root, failures)
    groups = check_uniformity(root, failures)

    if failures:
        print("native cfg-gate check failed:")
        for failure in failures:
            print(f"  - {failure}")
        print(
            "\nA native module declared without the gate compiles on hosts that "
            "cannot link MLX/Metal; the sibling pattern is the contract."
        )
        return 1
    print(
        f"native cfg gates OK ({strict} declarations in {STRICT_LIB.as_posix()}, "
        f"{groups} uniform sibling groups)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
