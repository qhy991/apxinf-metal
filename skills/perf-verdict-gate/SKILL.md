---
name: perf-verdict-gate
description: Record, correct, or reverse a performance or quality verdict with evidence that can be re-checked. Use when writing a measurement result or KEEP/NOT-WORTH entry, changing a deliberate default (precision, decode path, cache, quantization), porting an optimization to another model, or explaining a bottleneck attribution. Also use when a previous claim is found wrong and needs a dated correction.
---

# Performance verdict gate

A verdict is a claim other work builds on: a KEEP decides where the next day
goes, and a default flip decides what every user runs. In the 2026-11 week this
repository paid for verdicts that had to be retracted within 2–20 hours; the
expensive unit was never the re-run, it was the published claim other sessions
acted on. This gate is the checklist that would have caught those cases.

Evidence for each rule is in `docs/mario-opt/QWEN3-TTS-BASELINE.md` and
`doc/optimization-transfer-rules.md`; the ledger format below is compatible with
`docs/mario-opt/QWEN3-DECODE.md`.

## 0. Before measuring anything

- **Is the lever already taken?** Read the target's projection/kernel code first.
  Clef already runs a Q4 checkpoint through `quantized_matmul`, so "port W8 to
  Clef" had nothing to port. The answer is in the code, not in a benchmark.
- **Does the transfer precondition hold on *this* target?** The lever selection
  and its pre-check belong to [optimization-transfer-rules](../../doc/optimization-transfer-rules.md);
  run that pre-check here instead of inheriting the source model's sign.
- **Write the gate and the decision rule into the ledger entry now**, before the
  numbers exist:

  ```
  Gate: <the metric and threshold that decides KEEP/NOT-WORTH, e.g. "RTF <= 0.85
        with ASR CER <= BF16 CER + 0.02 and unchanged audio duration">
  Decision rule: <what change would make this the default, and what would keep
        it opt-in; state the axis order when quality, speed and load cost disagree>
  ```

  A criterion adopted after seeing the data is not a gate. If the gate turns out
  to be wrong, append a dated amendment; do not silently re-pick it.

## 1. Prove the arm engaged

Two arms that produce *identical* output are usually the same arm, not perfect
parity: in this window a "clean KEEP" was measured by a binary built before the
feature existed, so the `APXINF_TTS_W8_*` variables were no-ops and the
experiment compared BF16 to itself. It read as 100 % code agreement.

- Emit a marker from the treatment path (`W8 decode copies on 35 projections`)
  and grep the run output for it; a missing marker means the arm did not run.
- Run each arm through
  `scripts/record_measurement.py --out <dir> --label <arm> --binary <path> --expect-log <marker> -- <command>`.
  It writes one JSON manifest per arm (commit, dirty state, binary hash,
  `APXINF_*` variables, top CPU consumers, swapouts) and exits 3 when the marker
  is absent, so an unengaged arm cannot be recorded as a result. Cite that
  manifest path in the verdict block.
- Byte-identical output on a perturbing change (quantization, reordering) is a
  red flag to investigate, not a pass.
- State the engine's own quality metric before using it: "same duration" and
  "still terminates" are not "same speech". Pick the gate the artifact needs
  (token parity for decode, ASR round-trip for TTS, reference output for vision).

## 2. Record artifact identity and host state

Every number carries the conditions it was taken under:

- commit (`git rev-parse HEAD`), dirty-tree status, binary hash
  (`sha256sum <binary>`), feature flags, env overrides;
- host: `ps -Ao pid,pcpu,etime,comm | sort -k2 -rn | head -5` and `vm_stat`
  swapouts. A logged-in desktop session has held a core for days here and moves
  absolute numbers by ±30 %; paired deltas inside one window survive, absolutes
  do not.
- If a system UI process is above ~20 % CPU or swapouts moved, label the run
  *contaminated/reference only* and do not use it for a verdict.

## 3. Measure paired, ordered, repeated

- Alternate the arms inside one window (ABBA/BAAB), three rounds minimum, and
  report the **paired delta**; the same code re-measured on the same host has
  produced 13.66 / 15.01 / 13.56 ms absolute for a stable −44 % delta.
- Never conclude from one arm, one run, or one "quiet-looking" window. A default
  was once blocked by a load-cost figure whose own brackets overlapped
  (4.07–5.37 s vs 4.64–4.90 s); overlapping ranges are not a difference.
- If the arms cannot be interleaved, say so and downgrade the claim to
  "indicative".

## 4. Do the attribution arithmetic

Before naming a mechanism, write the arithmetic that separates the candidates:

- launches: `launches × per-launch cost` vs wall — 150 × 6.7 µs ≈ 1 ms cannot
  explain a 37 ms frame, so it is not dispatch-bound;
- bytes: `bytes_per_step × steps ÷ wall` vs the machine's measured bandwidth —
  2.04 GB ÷ 37 ms ≈ 55 GB/s says the lever is bytes, not launches;
- both numbers must come from the same artifact. A skeleton/dispatch probe is an
  upper bound on isolated launches, not a budget for a graph.

If the arithmetic does not fit, the mechanism is unknown: write "unknown" and
say what would separate the candidates. An attribution that cannot be separated
by the arithmetic is a guess, and guesses are what get retracted.

## 5. Write the verdict block

```
## <statement, dated> (YYYY-MM-DD)
Status: KEEP | NOT-WORTH | INCONCLUSIVE | REVERTED
Claim: <one sentence a reader can falsify>
Evidence: <commit sha and/or devlocal/<feat>/results/<run>.json>
Gate: <the pre-declared gate and the measured value against it>
Arms: <N rounds, order, swapouts per arm, paired delta + spread>
Artifact: <commit, binary hash, flags>   Host: <ps top, swapouts>
Caveats: <what this does not establish>
Supersedes: <link to the claim this replaces, if any>
```

Keep the negative results. A rejected direction ships as a measurement in the
line's document, never as dead code (`doc/optimization-transfer-rules.md`).

## 6. Correcting an earlier claim

Corrections are claims too and get the same gate. In this window 3 of 4
corrections were themselves amended within a day, mostly because they named a
cause they had not isolated.

- Supersede in place: add `Superseded YYYY-MM-DD by <section>` at the top of the
  old claim and leave it visible. Do not append a contradicting section and leave
  both readable as current — a ledger that says "stays the explicit opt-in" at
  one line and "is the default" seven lines later costs a reader the same audit
  again.
- Say which of the two it is: **retraction** (the number was wrong), **reversal**
  (the evidence changed), or **re-attribution** (the number was right, the cause
  was wrong). Only a reversal needs a new decision rule.
- Check whether the mechanism you are blaming is the one the diff changed: a load
  cost attributed to "host noise" in the reversal had been removed by the code
  fix in the previous commit.

## 7. Changing a deliberate default

- A default is a policy decision, not a measurement. It needs the gate above plus
  a `Decision:` line naming the axes in order (quality, speed, load cost) and the
  threshold for each.
- Do not reverse a default within the same session/day on the same evidence
  class; if new evidence appears, state which class it is and supersede the
  previous decision with a dated amendment.
- State the opt-out explicitly in the code comment and in the ledger
  (`APXINF_...=0` restores the previous behaviour) and pin the default with the
  smallest test the crate can afford.

## 8. What is automated

`scripts/check_repo_guards.sh --structure-only` (also run by the
`repo-guards` workflow on every push and by the optional pre-push hook) covers
the mechanical part: manifest/target integrity, native `cfg` gate consistency,
and check-script wiring. Nothing mechanical can validate a claim — the rest of
this skill is deliberately human-in-the-loop, because the recurring errors were
judgement errors (gate substitution, unpaired arms, attribution without
arithmetic), not formatting ones.
