#!/usr/bin/env python3
"""Check that every structural check script is actually wired to something.

Motivation (2026-11 retro): `scripts/check_kernel_architecture.sh` was still
shipped and still printed "passed" although every rule in it targets
`crates/apxinf-cuda/`, a crate deleted in `a5405cab` and replaced by
`crates/apxinf-cuda-new/`. Nothing referenced it: no workflow, no document, no
other script. A gate that answers "passed" about code that no longer exists is
worse than no gate, because it is counted as coverage.

This script enforces the two directions of the wiring contract:

  * every `scripts/check_*.(py|sh)` is referenced by at least one workflow,
    document, skill, or other script (so it cannot rot unnoticed);
  * scripts referenced by workflows in the current checkout exist.

Exit status: 0 when clean, 1 when a check script is orphaned or a referenced
script is missing.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

# References are looked for in these trees/files (repo-relative globs).
REFERENCE_SOURCES = (
    "AGENTS.md",
    "README.md",
    "TODO.md",
    ".github/workflows/*.yml",
    "doc/**/*.md",
    "docs/**/*.md",
    "skills/**/*.md",
    "scripts/*",
)
SKIP_REFERENCE_FILES = {"scripts/check_guard_wiring.py"}
SCRIPT_REF = re.compile(r"scripts/([A-Za-z0-9_.-]+\.(?:py|sh))")

# A check script may be intentionally parked; each entry needs a reason.
ALLOW_ORPHANS: dict[str, str] = {}


def reference_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in REFERENCE_SOURCES:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                continue
            if relative in SKIP_REFERENCE_FILES:
                continue
            if path == root / "scripts" / "check_guard_wiring.py":
                continue
            files.append(path)
    return sorted(set(files))


def check_scripts(root: Path) -> list[Path]:
    return sorted(
        path
        for pattern in ("scripts/check_*.py", "scripts/check_*.sh")
        for path in root.glob(pattern)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()

    files = reference_files(root)
    referenced: dict[str, list[str]] = {}
    for path in files:
        text = path.read_text(errors="replace")
        source = path.relative_to(root).as_posix()
        for name in SCRIPT_REF.findall(text):
            referenced.setdefault(name, []).append(source)

    failures: list[str] = []
    scripts = check_scripts(root)
    for script in scripts:
        name = script.name
        if name in referenced:
            continue
        if name in ALLOW_ORPHANS:
            continue
        failures.append(
            f"scripts/{name}: no workflow, document, skill or script references it; "
            "either wire it into scripts/check_repo_guards.sh or delete it "
            "(a dead gate prints 'passed' about code that no longer exists)"
        )

    script_names = {script.name for script in scripts}
    # Only workflow references are checked for existence: a document may
    # describe a one-off script that was never committed (the d3 campaign
    # notes do), but a workflow that names a missing script is broken CI.
    for workflow in sorted(root.glob(".github/workflows/*.yml")):
        text = workflow.read_text(errors="replace")
        for name in SCRIPT_REF.findall(text):
            if name in script_names:
                continue
            if (root / "scripts" / name).exists():
                continue
            # PI05 reads its pre-migration checker from the PR base. Only omit
            # the assignment when the variable is used exclusively by git show.
            assignment = re.search(rf"(?m)^[ \t]*(\w+)=scripts/{re.escape(name)}[ \t]*$", text)
            if assignment and text.count(f"scripts/{name}") == 1:
                variable = "$" + assignment[1]
                if text.count(variable) == 1 and f'git show "$BASE_SHA:{variable}"' in text:
                    continue
            failures.append(
                f"scripts/{name}: named by "
                f"{workflow.relative_to(root).as_posix()} but not present"
            )

    if failures:
        print("guard wiring check failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(
        f"guard wiring OK ({len(scripts)} check scripts, "
        f"{len(referenced)} referenced script paths)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
