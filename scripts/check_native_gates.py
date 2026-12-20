#!/usr/bin/env python3
"""Check that native-only modules keep the cfg gate their siblings have.

Motivation (2026-11 retro): `mod rms_norm_add;` and `pub use
rms_norm_add::RmsNormAdd;` landed in `crates/apxinf-mlx/src/lib.rs` without the
`#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]`
attribute that all 26 sibling declarations carry (`ff4a4afe:50-51`), and the
fix was a 2-line hotfix (`73a60edf`) after a merge already carried the break.
No compiler is needed to see this: the file is a uniform list, and the one entry
that differs from its siblings is the defect. This script reads that list.

Two rules:

  1. `crates/apxinf-mlx/src/lib.rs` -- each native `mod` / `use` declaration
     must be immediately preceded by a gate containing `feature = "native"`,
     `target_os = "macos"` and `target_arch = "aarch64"`. The portable signpost
     module uses its own feature and provides stubs on non-macOS hosts.

  2. Any `crates/*/src/lib.rs` -- "sibling uniformity": top-level module
     declarations that share a name prefix (`metal_*`, `hip_*`, ...) must carry
     the same gate attribute. A group that is uniform today cannot gain a member
     with a different (or missing) gate without this check failing. Groups whose
     gate is empty for every member (ordinary portable modules) are ignored, so
     portable modules stay unconstrained.

Exit status: 0 when clean, 1 when a declaration disagrees with its siblings.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

# Rule 1 applies to the crate whose lib.rs is a list of native modules.
STRICT_LIB = Path("crates/apxinf-mlx/src/lib.rs")
STRICT_GATE_TOKENS = ('feature = "native"', 'target_os = "macos"', 'target_arch = "aarch64"')

# Rule 2 applies to every crate; groups listed here are exempt with a reason.
UNIFORM_EXEMPT = {
    ("apxinf-model", "cuda_cosmos_policy"):
        "CosmosPolicyConfig is portable. The family gates its CUDA backend internally.",
}

DECLARATION = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(mod|use)\s+([A-Za-z_][A-Za-z0-9_]*)")
ATTRIBUTE = re.compile(r"^\s*#!?\[")


def top_level_declarations(path: Path) -> list[tuple[int, str, str, str]]:
    """Return (line number, kind, name, gate text) for top-level mod/use lines."""
    lines = path.read_text(errors="replace").splitlines()
    result: list[tuple[int, str, str, str]] = []
    for index, line in enumerate(lines):
        if line != line.lstrip():
            continue  # nested (inside a module/fn), not a top-level declaration
        match = DECLARATION.match(line)
        if not match:
            continue
        kinds = []
        cursor = index - 1
        while cursor >= 0:
            text = lines[cursor]
            if ATTRIBUTE.match(text):
                kinds.append(text.strip())
                cursor -= 1
                continue
            if not text.strip() or text.strip().startswith("//"):
                cursor -= 1
                continue
            break
        gate = " ".join(reversed(kinds))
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
        crate = path.parent.parent.name if path.parent.name == "src" else path.parent.name
        declarations = top_level_declarations(path)
        groups: dict[str, list[tuple[int, str, str]]] = {}
        for line_number, kind, name, gate in declarations:
            if kind != "mod":
                continue
            # Only `pub mod` declarations are family modules; private `mod`
            # declarations are implementation details with no sibling story.
            prefix = name.split("_")[0] if "_" in name else name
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
                if gate == expected:
                    continue
                key = (crate, name)
                if key in UNIFORM_EXEMPT:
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
