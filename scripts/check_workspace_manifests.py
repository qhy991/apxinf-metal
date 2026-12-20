#!/usr/bin/env python3
"""Check Cargo manifest syntax, target names, source paths and feature requirements."""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
TARGET_KINDS = ("bin", "example", "bench", "test")
# Ignore generated trees inside the checkout, even when the checkout itself
# lives under another worktree's devlocal directory.
SKIP_DIRS = {"target", "devlocal", ".git", "node_modules"}

# cargo's default source path per target kind when `path` is omitted.
DEFAULT_PATH = {
    "bin": "src/bin/{name}.rs",
    "example": "examples/{name}.rs",
    "bench": "benches/{name}.rs",
    "test": "tests/{name}.rs",
}

# `use foo::bar`, `foo::bar(...)` -- enough to tell whether an example touches a
# dependency crate directly. A lone `foo` identifier (a local variable) does not
# match because the module path separator is required.
CRATE_REF = re.compile(r"\b([a-z][a-z0-9_]*)\s*::")

# The dual-backend D3 example gates only its Metal cache trim. Match an entire
# simple if statement so an ungated reference elsewhere still fails the check.
MLX_ONLY_IF = re.compile(
    r'(?m)^[ \t]*#\[cfg\(all\(feature = "mlx", target_os = "macos", target_arch = "aarch64"\)\)\]'
    r'\s*if\b[^{};]*\{[^{}]*\}'
)


def workspace_member_dirs(root: Path) -> list[Path]:
    """Return the directories that hold a manifest to check (root first)."""
    dirs: list[Path] = []
    root_manifest = root / "Cargo.toml"
    if root_manifest.is_file():
        dirs.append(root)
        data, _ = parse_manifest(root_manifest)  # check_crate reports parse errors.
        for member in (data or {}).get("workspace", {}).get("members", []):
            paths = sorted(root.glob(member)) if any(c in member for c in "*?[") else [root / member]
            for path in paths:
                if path not in dirs and (path / "Cargo.toml").is_file():
                    dirs.append(path)
    for path in sorted(root.glob("crates/*/Cargo.toml")):
        directory = path.parent
        if directory not in dirs:
            dirs.append(directory)
    return dirs


def parse_manifest(path: Path) -> tuple[dict | None, str | None]:
    try:
        return tomllib.loads(path.read_text()), None
    except (tomllib.TOMLDecodeError, OSError) as error:
        return None, f"cannot read: {error}"


def dependency_features(data: dict) -> dict[str, set[str]]:
    """Map an optional dependency name to the features that enable it."""
    features: dict[str, set[str]] = {}
    for feature, enabled in data.get("features", {}).items():
        for item in enabled:
            if isinstance(item, str) and item.startswith("dep:"):
                features.setdefault(item[len("dep:") :], set()).add(feature)
    return features


def optional_dependencies(data: dict) -> set[str]:
    tables = ("dependencies", "dev-dependencies", "build-dependencies")
    return {
        name
        for scope in (data, *data.get("target", {}).values())
        for section in tables
        for name, spec in scope.get(section, {}).items()
        if isinstance(spec, dict) and spec.get("optional")
    }


def resolve_target_candidates(
    crate_dir: Path, kind: str, entry: dict, package_name: str | None
) -> list[Path]:
    """Return the source files cargo may use for this target, in order."""
    name = entry["name"]
    if "path" in entry:
        return [crate_dir / str(entry["path"])]
    default = crate_dir / DEFAULT_PATH[kind].format(name=name)
    candidates = [default, default.parent / name / "main.rs"]
    if kind == "bin" and name == package_name:
        candidates.append(crate_dir / "src" / "main.rs")
    return candidates


def check_crate(
    root: Path, crate_dir: Path, failures: list[str], checked: list[str]
) -> None:
    manifest_path = crate_dir / "Cargo.toml"
    relative = manifest_path.relative_to(root)
    data, error = parse_manifest(manifest_path)
    if data is None:
        failures.append(
            f"{relative}: does not parse -- {error}.\n"
            "  A flattened target header (`name = ...` without its own `[[example]]`) "
            "reports as a duplicate key."
        )
        return

    package_name = data.get("package", {}).get("name")
    feature_names = set(data.get("features", {}))
    dep_features = dependency_features(data)
    optional_deps = optional_dependencies(data)

    for kind in TARGET_KINDS:
        entries = data.get(kind, [])
        if isinstance(entries, dict):
            entries = [entries]
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                failures.append(f"{relative}: [[{kind}]] entry is not a table")
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                failures.append(
                    f"{relative}: [[{kind}]] entry without a `name` "
                    f"(keys: {sorted(entry)}) -- usually a header eaten by a merge"
                )
                continue
            checked.append(f"{package_name}:{kind}:{name}")
            if name in seen:
                failures.append(f"{relative}: duplicate [[{kind}]] name {name!r}")
            seen.add(name)

            required = entry.get("required-features", [])
            for feature in required:
                text = str(feature)
                if "/" in text:
                    dep = text.partition("/")[0]
                    if dep not in data.get("dependencies", {}):
                        failures.append(
                            f"{relative}: [[{kind}]] {name!r} required-features "
                            f"names unknown dependency {dep!r}"
                        )
                    continue
                if text not in feature_names:
                    failures.append(
                        f"{relative}: [[{kind}]] {name!r} required-features "
                        f"names unknown feature {text!r}"
                    )

            candidates = resolve_target_candidates(crate_dir, kind, entry, package_name)
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if path is None:
                tried = ", ".join(
                    candidate.relative_to(root).as_posix() for candidate in candidates
                )
                failures.append(
                    f"{relative}: [[{kind}]] {name!r} resolves to no file "
                    f"(tried {tried}); if the tool was deleted, remove the entry, "
                    "and if it lives on another branch, land it (AGENTS.md: "
                    "reusable tooling)"
                )
                continue

            if kind != "example" or not optional_deps or path.parent.name != "examples":
                continue
            text = path.read_text(errors="replace")
            if "mlx" in dep_features.get("apxinf-mlx", set()):
                text = MLX_ONLY_IF.sub(lambda m: m[0].replace("apxinf_mlx::", ""), text)
            referenced = {
                match
                for match in CRATE_REF.findall(text)
                if match in optional_deps or match.replace("_", "-") in optional_deps
            }
            enabled = {
                feature
                for dependency in referenced
                for feature in dep_features.get(dependency, set())
                | dep_features.get(dependency.replace("_", "-"), set())
            }
            declared = {str(item) for item in required}
            if not enabled or enabled & declared:
                continue
            failures.append(
                f"{relative}: [[{kind}]] {name!r} uses optional dependencies "
                f"{sorted(referenced)} but declares required-features "
                f"{sorted(declared)}; add one of {sorted(enabled)} so the default "
                "build does not try to compile it"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="checkout to inspect (default: the repository this script lives in)",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    failures: list[str] = []
    checked: list[str] = []

    crates = workspace_member_dirs(root)
    if not crates:
        print(f"no Cargo.toml found under {root}", file=sys.stderr)
        return 1
    for crate_dir in crates:
        if SKIP_DIRS.intersection(crate_dir.relative_to(root).parts):
            continue
        check_crate(root, crate_dir, failures, checked)

    if failures:
        print("workspace manifest check failed:")
        for failure in failures:
            print(f"  - {failure}")
        print(
            f"\n{len(failures)} failure(s) across {len(crates)} manifest(s); "
            f"{len(checked)} target(s) checked."
        )
        return 1
    print(f"workspace manifests OK ({len(crates)} manifests, {len(checked)} targets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
