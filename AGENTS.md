# Repository Instructions

## Branches

Read [Branch Convention](doc/branch-convention.md) before creating a branch. In
short: one branch per model line and backend, listed in
[doc/lanes.tsv](doc/lanes.tsv); temporary work goes on
`wip/<lane>/<slug>-<yyyymmdd>`; documentation and small fixes go on the lane,
not on a branch of their own. Do not put a machine name, an agent name, or a
random hash in a branch name. Do not delete a branch unless it has no unique
commit or its tip is tagged `attic/<name>`, and never delete `main`, a lane, or
the head or base of an open pull request. Run `scripts/branch-audit.sh` before
a release.

## Development artifacts

- This policy applies to ordinary development sessions, skills, and workflows.
- Store task-generated intermediate artifacts under
  `<project-root>/devlocal/<feat-name>/`.
- `project-root` is the root of the project or Git worktree being modified,
  not the session's parent directory or the skill's installation directory.
- Use a stable, concise kebab-case feature name. Reuse the feature directory
  across related sessions; use separate run subdirectories for repeated
  experiments to preserve existing evidence.
- Intermediate artifacts include analysis reports, plans, experimental code,
  one-off scripts, debug probes, logs, benchmark results, traces, screenshots,
  generated captures, and agent state. Create subdirectories such as `reports/`,
  `scripts/`, `logs/`, and `results/` only as needed.
- Do not scatter these artifacts across `doc/`, `docs/`, `scripts/`, `tests/`,
  or the project root. Skill and workflow default output paths must follow
  this policy. An explicit user-specified output location takes precedence.
- Keep maintained product code, tests, reusable tools, and formal documentation
  in their established project locations. When promoting an intermediate
  artifact into a maintained deliverable, curate it and update its references.
- `devlocal/` is ignored by Git. Do not force-add its contents; keep the review
  diff limited to maintained deliverables. Verify ignore rules and the diff
  before preparing a review.
- Reuse existing external checkpoints, reference repositories, and datasets in
  place; record their paths and revisions in the feature directory rather than
  copying or moving them merely to satisfy this layout. Keep credentials out
  of generated artifacts.
- Existing build and dependency caches may retain their tool-managed locations.
  Use explicit output-directory options for task-specific reports and runs.

## Model integration and module ownership

When adding a family, changing precision/preparation, or moving model code, read
[Model Layer Architecture](doc/model-layer-architecture.md#current-module-names-and-responsibilities)
and [Adding a New Model](doc/adding-a-new-model.md) from the checkout being modified.
Use [model-port-workflow](skills/model-port-workflow/SKILL.md) for a full port.
Keep module/capability docs and relevant skills in the same change; historical
Session/Network proposals are not current integration APIs.

A new native module copies its siblings' gate. In `crates/apxinf-mlx/src/lib.rs`
every `mod`/`use` declaration carries
`#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]`;
in `crates/apxinf-model/src/lib.rs` a `metal_*` / `hip_*` family module carries the
same gate as the rest of its prefix group. `scripts/check_native_gates.py` enforces
both; do not add a declaration "temporarily" without it.

## Verify the tree before it lands

- Run `scripts/check_repo_guards.sh --structure-only` before every push (seconds;
  `git config core.hooksPath scripts/hooks` installs it as a pre-push hook) and
  the full `scripts/check_repo_guards.sh` when changing manifests, module
  declarations, model families, or check scripts.
- Exit code `2` means the structure is clean and an architecture violation is
  open: schedule it, do not paper over it with `|| true`.
- A merge does not inherit the PR's checks. The 2026-11 retro's two costliest
  breakages were present in a PR head and merged 86 s after the commit that
  introduced them (`ff4a4afe` -> #81 -> hotfixes #82/#83): confirm the check
  finished green on the tree you are merging, and re-run the guards on the merge
  result.
- A `[[bin]]`/`[[example]]` in a manifest must keep its file. A declared target
  whose file vanished is the signature of tooling that was stranded on another
  branch; `scripts/check_workspace_manifests.py` fails on it.

## Claiming a performance or quality result

Read [perf-verdict-gate](skills/perf-verdict-gate/SKILL.md) before writing a
verdict, flipping a deliberate default, or porting an optimization to a new
model. In the 2026-11 window, 26 of 109 commits edited two verdict ledgers and
six were corrections or reversals; the protocol in that skill is the cheapest
known way to stop paying for the same ones. Non-negotiables:

- Pre-declare the acceptance gate and the decision rule (`Gate:`, `Decision:`)
  in the ledger entry *before* measuring; a criterion adopted after seeing the
  data is not a gate.
- Prove the arm engaged (a marker in the output, a distinct code path). Two arms
  that produce byte-identical output mean the treatment was a no-op, not parity.
  Run each arm through
  `scripts/record_measurement.py --out <dir> --label <arm> --expect-log <marker> -- <command>`;
  it stamps the commit, dirty state, binary hash and host state into one JSON
  manifest and exits non-zero when the marker never appears.
- Record artifact identity (commit, dirty tree, binary hash, feature flags) and
  host state (`ps -Ao pid,pcpu,etime,comm | head -5`, `vm_stat` swapouts) with
  every number; pair the arms and report the paired delta, never one absolute run.
- An attribution ("dispatch-bound", "bandwidth-bound", "thermal") needs the
  arithmetic line that separates the mechanisms. If the arithmetic does not fit,
  the mechanism is unknown.
- Supersede a claim in place with a dated amendment (`Superseded YYYY-MM-DD`)
  and leave the old text visible; never append a contradicting section and leave
  both readable as current.

## Reusable tooling belongs on the integration branch

- A tool another session will run (`src/bin/`, `scripts/`, an example a document
  tells you to run) lands on the integration branch in the same change that
  first uses it. Comparison branches are not storage: this window re-created
  `src/bin/apxinf-latency-worker.rs` (456 lines) twice from an unmerged branch.
- Before re-implementing a tool or a measurement, check the tree and the open
  branches for it (`git log --all --oneline -- <path>`, `git branch --contains`).
- A check script may not be an orphan: wire it to a workflow, a document, or
  `scripts/check_repo_guards.sh`, or delete it. A gate aimed at code that no
  longer exists prints "passed" and is worse than no gate
  (`scripts/check_guard_wiring.py` enforces this).
