#!/usr/bin/env python3
"""Check that every workspace manifest declares targets that actually work.

Motivation (2026-11 retro): a merge flattened one `[[example]]` header so that
two `name = ...` keys landed in the same table, and the merge was landed as-is
(`ff4a4afe`, merged in `651131b4`); the fix was a 2-line hotfix (`4d246a43`). The
next hotfix (`73a60edf`) fixed a sibling whose `required-features` gate was lost
in the same edit. Both were visible from the manifest alone, without a compiler:

  python3 -c 'import tomllib; tomllib.load(open(...,"rb"))'  # duplicate key
  cargo metadata --no-deps --format-version 1               # 0.3 s, no build

This script needs neither cargo nor a network: it parses the manifests with the
standard library and resolves target paths on disk, so it runs in milliseconds
on any host and in any CI job.

Checks, for the root manifest and every workspace member:

  1. the manifest parses (a flattened `[[example]]`/`[[bin]]` header is reported
     with the parser's own line:column);
  2. every `[[bin]]` / `[[example]]` / `[[bench]]` / `[[test]]` has a `name`;
  3. no two targets of the same kind share a name;
  4. every target resolves to an existing file: an explicit `path`, or the
     cargo default (`src/bin/<name>.rs`, `examples/<name>.rs`, `benches/...`,
     `tests/...`; `<name> == package name` may use `src/main.rs` /
     `src/lib.rs`). A manifest entry whose file is gone means the tooling was
     deleted or stranded on another branch -- see AGENTS.md "Reusable tooling";
  5. every entry of `required-features` names a feature of the crate itself or a
     `dependency/feature` pair of one of its dependencies;
  6. an example that references an *optional* dependency unconditionally must declare a
     `required-features` entry that enables that dependency. This is the check
     that would have kept `rms_norm_add_check` gated like its `mlx` siblings
     (`4d246a43` republished the entry without it) and it costs one regex per
     example.

Exit status: 0 when clean, 1 when any check fails.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
TARGET_KINDS = ("bin", "example", "bench", "test")
# Paths that hold no maintained product code; scanning them would only hide real
# problems behind generated copies.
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
        try:
            data = tomllib.loads(root_manifest.read_text())
        except tomllib.TOMLDecodeError:
            # The root manifest error itself is reported by the caller.
            data = {}
        members = data.get("workspace", {}).get("members", [])
        for member in members:
            if any(char in member for char in "*?["):
                for path in sorted(root.glob(member)):
                    if (path / "Cargo.toml").is_file():
                        dirs.append(path)
            else:
                path = root / member
                if (path / "Cargo.toml").is_file():
                    dirs.append(path)
    # Non-workspace crates nested deeper than one level are still worth checking.
    for path in sorted(root.glob("crates/*/Cargo.toml")):
        directory = path.parent
        if directory not in dirs:
            dirs.append(directory)
    return dirs


def parse_manifest(path: Path) -> tuple[dict | None, str | None]:
    try:
        return tomllib.loads(path.read_text()), None
    except tomllib.TOMLDecodeError as error:
        return None, str(error)
    except OSError as error:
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
    result: set[str] = set()
    tables = ["dependencies", "dev-dependencies", "build-dependencies"]
    for section in tables:
        for name, spec in data.get(section, {}).items():
            if isinstance(spec, dict) and spec.get("optional", False):
                result.add(name)
            elif isinstance(spec, dict) and "package" in spec and spec.get("optional"):
                result.add(name)
    # target-specific dependency tables
    for target in data.get("target", {}).values():
        for section in tables:
            for name, spec in target.get(section, {}).items():
                if isinstance(spec, dict) and spec.get("optional", False):
                    result.add(name)
    return result


def resolve_target_candidates(
    crate_dir: Path, kind: str, entry: dict, package_name: str | None
) -> list[Path]:
    """Return the source files cargo may use for this target, in order."""
    name = entry.get("name")
    if not isinstance(name, str):
        return []
    if "path" in entry:
        return [crate_dir / str(entry["path"])]
    default = DEFAULT_PATH[kind].format(name=name)
    candidates = [crate_dir / default, crate_dir / Path(default).parent / name / "main.rs"]
    if kind == "bin" and name == package_name:
        candidates.append(crate_dir / "src" / "main.rs")
        candidates.append(crate_dir / "src" / "bin" / f"{name}.rs")
    return candidates


def check_crate(
    crate_dir: Path, failures: list[str], checked: list[str]
) -> None:
    manifest_path = crate_dir / "Cargo.toml"
    relative = manifest_path.relative_to(ROOT)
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
        seen: dict[str, int] = {}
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
            seen[name] = seen.get(name, 0) + 1

            required = entry.get("required-features", [])
            for feature in required:
                text = str(feature)
                if "/" in text:
                    dep, _, dep_feature = text.partition("/")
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
            if not candidates:
                continue
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if path is None:
                tried = ", ".join(
                    candidate.relative_to(ROOT).as_posix() for candidate in candidates
                )
                failures.append(
                    f"{relative}: [[{kind}]] {name!r} resolves to no file "
                    f"(tried {tried}); if the tool was deleted, remove the entry, "
                    "and if it lives on another branch, land it (AGENTS.md: "
                    "reusable tooling)"
                )
                continue

            if kind != "example":
                continue
            # Rule 6: an example touching an optional dependency directly needs
            # the feature that enables it.
            if not optional_deps or path.parent.name != "examples":
                continue
            text = path.read_text(errors="replace")
            if "mlx" in dep_features.get("apxinf-mlx", set()):
                text = MLX_ONLY_IF.sub(lambda m: m[0].replace("apxinf_mlx::", ""), text)
            referenced = {
                match
                for match in CRATE_REF.findall(text)
                if match in optional_deps or match.replace("_", "-") in optional_deps
            }
            if not referenced:
                continue
            enabled = {
                feature
                for dependency in referenced
                for feature in dep_features.get(dependency, set())
                | dep_features.get(dependency.replace("_", "-"), set())
            }
            if not enabled:
                continue
            declared = {str(item) for item in required}
            if enabled & declared:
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

    global ROOT
    ROOT = args.root.resolve()
    failures: list[str] = []
    checked: list[str] = []

    crates = workspace_member_dirs(ROOT)
    if not crates:
        print(f"no Cargo.toml found under {ROOT}", file=sys.stderr)
        return 1
    for crate_dir in crates:
        if any(part in SKIP_DIRS for part in crate_dir.parts):
            continue
        check_crate(crate_dir, failures, checked)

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


ROOT = DEFAULT_ROOT

if __name__ == "__main__":
    sys.exit(main())
