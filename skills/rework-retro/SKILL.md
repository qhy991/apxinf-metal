---
name: rework-retro
description: Turn a period of bugs, reverts, rollbacks and repeated edits into shared root causes and exactly one durable owner per prevention. Use for a weekly or sprint retrospective on this repository, "why do we keep fixing the same thing", rework/rollback analysis, or deciding whether a lesson belongs in a check script, a rule, or a skill. Not for reviewing one change, one incident postmortem, or a performance verdict (use perf-verdict-gate).
---

# Rework retrospective

The output of a retrospective is not a list of what broke. It is (a) a small set
of root causes that explain several incidents at once, and (b) one durable owner
per prevention, so the same cost is not paid again. A retrospective that ends
with "be more careful" has produced nothing.

Keep a period of three days to two weeks. Shorter than that and there is no
repetition to find; longer and the window is dominated by unrelated work.

## 1. Fix the window and the integration ref

- Window: exclusive `--until`. State the timezone; commit timestamps are local.
- Integration ref: `HEAD` means "work stranded relative to the tree being
  reviewed"; pass `--integration origin/main` when auditing what shipped.
- Check whether the repository actually has **one** integration line. In this
  repository `main`, `origin/main` and `upstream/main` diverged in 2026-11, which
  is itself a finding: dual lineages cause the same patch to land twice.

## 2. Mechanical evidence first — `scripts/retro_scan.py`

```
scripts/retro_scan.py --since 2026-11-10 --until 2026-11-18 \
    --out devlocal/<feat>/evidence
```

It writes `scan.md` + `scan.json` (stdlib only, read-only; ~13 s for a
110-commit week with 33 merges, ~10 s for a 390-commit window without merges —
merge inspection dominates, so cap merges with `--skip-merge-drops` and patch-ids
with `--max-patch-ids` on very wide windows). Sections: corrective
commits, rebase rework, decision-change candidates, patch-id duplicates, churn,
same-file repeat repairs, cascades, unlanded work, merge drops, and **G: deleted
code still referenced**. Read **G first** — a gate that answers about a deleted
tree is the cheapest defect to find and the most expensive to keep — then check
the data-quality warnings at the top of the file. Read everything as
**observations, not conclusions**:

- Section A is a keyword heuristic. A branch name like
  `agent/tts-w8-correction` produces false positives; a deliberate reversal
  ("becomes the default") produces false negatives. Read the full commit list
  once by hand.
- A duplicate patch-id pair is labelled `duplicate-landing` (same author date,
  written twice) or `replay` (same author date, re-applied to another base);
  only the first is waste.
- **Squash merges break "unlanded".** The scan marks a commit "squashed" when its
  subject appears in a landed commit's body; in one measured window 88 % of
  "unlanded" commits were squashes, not stranded work. Treat section E's
  stranded count as the signal, not the raw unlanded count.
- If the top of the file warns about same-instant clusters, the history was
  bulk-imported or replayed and every interval in sections D and D2 is noise.
- A cascade is the useful signal: one offending commit repaired twice
  (`ff4a4afe` → #82 and #83 in 2026-11). A multi-day gap is not a cascade.
- Merge drops must be zero. A non-zero row means a side-branch change silently
  disappeared; escalate it before anything else in the report.

**What the scan cannot establish** (state these gaps in the report instead of
inferring past them): CI red/green or whether a check was required; whether a
merge conflict resolution was correct; partial-hunk drops inside a hand-resolved
merge; the difference between a stranded commit and a squash outside the
subject-matching heuristic; token, GPU-hour or dollar cost of a re-run.

## 3. Judgment pass — what the scan cannot see

1. **Classify every corrective commit's intent** by reading its diff, not its
   subject: code repair / correction of a published claim / reversal of a
   decision / restore of stranded work / new work with a fix-shaped word.
2. **Reconstruct claim lifetimes** in the verdict ledgers (section C's
   `verdict-ledger` rows; in this repository `docs/mario-opt/`, which only exists
   from a certain date — follow the churn ranking, do not assume the path): quote the before text, quote the after text, compute how long the
   wrong claim was live. The ledger is the artifact other sessions act on, so a
   wrong claim there costs more than a wrong line of code.
3. **Build the "rule existed but did not fire" table**: rule text and the commit
   that landed it, the incident it failed to prevent, and the delta between them.
   A rule that no workflow and no skill references is prose, and the table will
   show it: in 2026-11 a rule was violated 8 hours after it was written in the
   same file, by the same author.
4. **Cost the incidents with a stated method** (wall-clock between claim and
   correction, duplicated lines, patch-identical landings, dead branches, bytes
   of duplicated worktrees). Say what the method cannot see (token cost, GPU
   hours, whether CI was red).
5. For each incident ask **"what would have caught this, at which step?"** — not
   "how do we prevent this in general". The answer is usually a step boundary
   (manifest read, push, merge, pre-declared gate), and that answer decides the
   owner in step 4.

## 4. Consolidate root causes

One root cause per distinct mechanism. A short window may honestly contain one;
a long one usually contains five or six. Do not pad the list to a target number
and do not merge two mechanisms to shorten it. Each root cause needs all four:

- **≥2 independent incidents** it explains (one incident is a bug, not a cause);
- a **mechanism** (a missing trigger, an ambiguous criterion, an unverified
  premise) — never a person's care;
- the **counterevidence** you checked: which incidents it does *not* explain, and
  which practices it would wrongly condemn;
- the **cheapest intervention** consistent with it.

Merge candidates that reduce to the same mechanism. A cause that survives only
by re-describing one incident belongs in the report as an incident.

## 5. Place each prevention in exactly one owner

| Evidence the prevention is the right tool | Owner |
|---|---|
| A structural invariant read from files (manifest, registry list, `cfg` gate, dashed naming), checkable in seconds without a build or a device | `scripts/check_*.py` + `scripts/check_repo_guards.sh` + a `push`-and-`pull_request` workflow; optionally `scripts/hooks/pre-push` |
| A repeated judgement under uncertainty (gate selection, attribution, paired measurement, decision records) | a skill with an imperative protocol; one skill per bounded job |
| Repository-specific workflow discipline (where artifacts go, when to run guards) | project `AGENTS.md`, a few lines, pointing to the skill or script — not a copy of it |
| The lesson is only true for this period, this incident, this experiment | `devlocal/<feat>/reports/`; **no** durable change |
| The mechanism was an unread rule, not a missing one | fix the trigger (workflow path filter, pre-push hook, skill trigger), not the wording |
| The mechanism was a gate that answers "passed" about code that no longer exists | delete it; a dead gate is worse than no gate |

This matrix covers owners *inside this repository*. Deciding where a lesson
belongs in an agent configuration that spans repositories is a different job
(see the `evolve-agent-playbook` skill); do not restate its rules here.

Promotion gate (all must hold): a live problem, a stable invariant or repeated
workflow, one canonical owner, and a net reduction in future ambiguity. If a
prevention duplicates a rule that already lives elsewhere, edit that owner
instead of adding a second one; if a skill already exists for the job, extend it
rather than creating a sibling.

## 6. Validate every new guard against history

A guard that does not fail on the incident it cites is decoration. Replay the
tree:

```
git archive <pre-fix-sha> | tar -x -C /tmp/pre-fix
python3 scripts/check_<name>.py --root /tmp/pre-fix     # must exit 1
python3 scripts/check_<name>.py --root .                # must exit 0
```

Only the structure checks accept `--root` (`check_workspace_manifests.py`,
`check_native_gates.py`, `check_guard_wiring.py`); the older boundary scripts
must be run from inside the extracted tree, so add a `--root` option to a new
checker rather than wrapping it. Then prove it is not a tautology with a fixture
under `/tmp`: a declared target whose file is missing, a flattened table, an
ungated module. Record both runs in the report. Also check the trigger: a check that no workflow runs, or a workflow
that only fires on `pull_request` while the incident came from a direct push,
still does not fire — that gap is the bug, not the check's absence.

## 7. Report contract

`devlocal/<feat>/reports/retro-<start>_<end>.md`, sections in this order:

1. one-paragraph verdict, the root causes named;
2. evidence base (window, commit/PR counts, what could not be established);
3. what happened (grouped by class, with intervals, not adjectives);
4. shared root causes (mechanism + incidents + counterevidence);
5. what was planted (file, what it catches, measured runtime, validation run);
6. open items that need an owner decision — say what you did *not* change;
7. success metrics with a baseline and a target per metric, so the next retro
   can test the defenses instead of repeating the review.

## 8. Run it with parallel strands, without duplicating them

Three read-only strands work well (git forensics, claim/ledger forensics, guard
inventory), one evidence file each, disjoint write scopes; the Lead synthesizes.
Give each strand the exact commands you expect, because otherwise every strand
re-derives the same churn counts — that duplication was itself visible in the
2026-11 run, and `scripts/retro_scan.py` exists to remove it. Strands must return
evidence with commit and file:line cites, and say what they could not establish.

## Anti-patterns

- Counting events instead of mechanisms ("12 corrective commits" is data, not a
  cause).
- Trusting a commit message as diagnosis: in 2026-11 a fix message claimed a
  merge flattened a manifest, while `git log -S` showed the same commit authored
  the breakage. Verify every causal claim against the diff.
- Proposing prevention without naming the incident it prevents and the step it
  fires at.
- Adding a rule to `AGENTS.md` when the failure was a missing trigger.
- Leaving a red gate unowned, or adding a guard no workflow runs.
- Appending a contradicting section to a ledger instead of superseding the old
  claim in place (see `perf-verdict-gate`).
