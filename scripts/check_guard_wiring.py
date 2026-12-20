#!/usr/bin/env python3
"""Find unreferenced check scripts and missing scripts in CI workflows."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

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
SCRIPT_REF = re.compile(r"scripts/([A-Za-z0-9_.-]+\.(?:py|sh))")


def reference_files(root: Path) -> list[Path]:
    return sorted({
        path
        for pattern in REFERENCE_SOURCES
        for path in root.glob(pattern)
        if path.is_file() and path != root / "scripts/check_guard_wiring.py"
    })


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

    referenced: set[str] = set()
    failures: list[str] = []
    for path in reference_files(root):
        text = path.read_text(errors="replace")
        names = SCRIPT_REF.findall(text)
        referenced.update(names)
        if path.parent != root / ".github/workflows":
            continue
        for name in names:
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
                f"{path.relative_to(root).as_posix()} but not present"
            )

    scripts = check_scripts(root)
    for script in scripts:
        if script.name not in referenced:
            failures.append(
                f"scripts/{script.name}: no workflow, document, skill or script references it; "
                "either wire it into scripts/check_repo_guards.sh or delete it "
                "(a dead gate prints 'passed' about code that no longer exists)"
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
