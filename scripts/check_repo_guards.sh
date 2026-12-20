#!/usr/bin/env bash
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

structure_only=0
for argument in "$@"; do
    case "$argument" in
        --structure-only) structure_only=1 ;;
        -h|--help)
            echo "Usage: scripts/check_repo_guards.sh [--structure-only]"
            echo "Exit codes: 0 passed, 1 structural failure, 2 model-family violation."
            exit 0
            ;;
        *) echo "unknown argument: $argument" >&2; exit 64 ;;
    esac
done

structure_failed=0
architecture_failed=0

run() {
    local group="$1" label="$2"
    shift 2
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
