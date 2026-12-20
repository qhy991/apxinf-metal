#!/usr/bin/env bash
# Run every cheap structural guard in one place.
#
# Why this exists (2026-11 retro): the two Nov-10 breakages (`4d246a43`,
# `73a60edf`) were both present in the PR head tree and both would have failed
# the existing `cargo check` job -- but every workflow in this repository is
# `pull_request`/`workflow_dispatch` triggered, no git hooks were installed, and
# the merge landed two minutes before the fix. Detection existed; enforcement
# did not. This script is the one command that a pre-push hook and the
# `repo-guards` workflow both run, so a merge tree is never unverified.
#
# Usage:
#   scripts/check_repo_guards.sh                 # structure + architecture
#   scripts/check_repo_guards.sh --structure-only
#
# Exit codes:
#   0  everything passed
#   1  a structural guard failed (manifest, cfg gate, guard wiring, cuda-new layering)
#   2  structure passed, but a pre-existing architecture violation is still open
#      (today: `crates/apxinf-model/src/metal_minicpm5/ane.rs` imports
#      `metal_clef`, recorded by `14c9cfff` -- see AGENTS.md "Model families")
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

structure_only=0
for argument in "$@"; do
    case "$argument" in
        --structure-only) structure_only=1 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $argument" >&2; exit 64 ;;
    esac
done

structure_failed=0
architecture_failed=0

run() {
    local group="$1"
    shift
    local label="$1"
    shift
    printf '== %-22s %s\n' "$label" "$*"
    if "$@"; then
        return 0
    fi
    echo "!! $label failed" >&2
    if [[ "$group" == structure ]]; then
        structure_failed=1
    else
        architecture_failed=1
    fi
}

run structure "manifests"        python3 scripts/check_workspace_manifests.py
run structure "native-gates"     python3 scripts/check_native_gates.py
run structure "guard-wiring"     python3 scripts/check_guard_wiring.py
run structure "cuda-new-layers"  python3 scripts/check_cuda_new_architecture.py

if [[ "$structure_only" == 1 ]]; then
    [[ "$structure_failed" == 0 ]] && echo "structure guards passed" && exit 0
    exit 1
fi

# Architecture gates. The family-boundary script is the one that was already red
# at the time of the retro (a direct commit bypassed every PR check); it stays
# visible here instead of being silently skipped.
run architecture "model-families" bash scripts/check_model_family_boundaries.sh

if [[ "$structure_failed" != 0 ]]; then
    echo "structural guards failed" >&2
    exit 1
fi
if [[ "$architecture_failed" != 0 ]]; then
    echo "structure passed; an architecture violation is open (fix it or record why it is deferred)" >&2
    exit 2
fi
echo "all guards passed"
exit 0
