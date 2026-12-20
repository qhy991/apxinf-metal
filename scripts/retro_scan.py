#!/usr/bin/env python3
"""Collect the mechanical half of a rework retrospective from git.

The 2026-11 retrospective (see `skills/rework-retro/SKILL.md`) found that the
expensive part of reviewing a week is not judgement, it is assembling evidence:
which commits were repairs, which files kept changing, which patches were landed
twice, which artifacts never reached the integration branch, and whether a merge
dropped a side change. This script answers those questions deterministically so
the retrospective starts from a table instead of a blank page.

It reports observations only. It does not classify intent, rank root causes, or
propose prevention -- those stay with the reviewer, because a keyword cannot tell
a deliberate reversal from a repair.

Sections (same letters the skill refers to):

  A. corrective commits     -- heuristic subject match, with the files they touched
  B. patch-id duplicates    -- identical diffs landed more than once
  C. churn ranking          -- commits per file, split into all/corrective/docs
  D. fix-on-fix chains      -- the same file repaired twice inside a short window
  E. unlanded work          -- commits and files not reachable from the integration ref
  F. merge drops            -- a side branch's change missing from the merge result

Usage:
  scripts/retro_scan.py --since 2026-11-10 --until 2026-11-18 \\
      --out devlocal/retro-20261117/evidence
  scripts/retro_scan.py --since 2026-11-10 --until 2026-11-18 --format json

Exit status: 0 on success (whatever it finds), 2 when git cannot answer a query.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTEGRATION_CANDIDATES = ("HEAD",)

# Subject or body words that mark a commit as repair-shaped. This is a recall
# heuristic, not a classifier: a deliberate reversal ("becomes the default") and
# a republished artifact are both corrective in effect and may carry none of
# these words. The skill says to read the full commit list once as well.
# A commit is "repair-shaped" when its subject opens with a repair verb, or when
# a documentation subject says it corrects/supersedes something, or a bench
# subject says it restores a tool. Bare nouns are excluded on purpose: the first
# version matched "add ... correctness probe" and "test ... regression evidence"
# (8 false positives in one window, found by an independent dry run).
CORRECTIVE_SUBJECT = re.compile(
    r"(?i)^(?:fix|hotfix|revert|restore|republish|reinstate|re-land)\b"
)
# Re-applying work to another base is rework, not a repair of a named commit;
# counting it as corrective inflates cascades and chains with housekeeping.
REWORK_SUBJECT = re.compile(r"(?i)^rebase\b")
CORRECTIVE_DOC = re.compile(r"(?i)^docs?\b.*\b(correct|retract|supersed|amend|revis|revoke)")
CORRECTIVE_TOOL = re.compile(r"(?i)^(?:bench|tools?)\b.*\brestore")
# A weaker bucket: commits that touch a verdict document or speak about a
# decision. Used to surface reversals the hard keywords miss.
DECISION_WORDS = re.compile(
    r"(?i)(verdict|default|opt-in|becomes|no longer|supersed|instead|retract|amend)"
)
VERDICT_PATHS = ("docs/mario-opt/", "doc/", "devlocal/")

FIELD = "\x1f"
RECORD = "\x1e"


@dataclass
class Commit:
    sha: str
    short: str
    date: datetime          # committer date: when it landed
    author_date: datetime   # author date: when it was written
    author: str
    subject: str
    parents: list[str]
    files: list[tuple[str, int, int]] = field(default_factory=list)
    patch_id: str | None = None

    @property
    def is_merge(self) -> bool:
        return len(self.parents) > 1

    @property
    def paths(self) -> list[str]:
        return [path for path, _added, _deleted in self.files]

    @property
    def touches_verdict_doc(self) -> bool:
        return any(path.startswith(VERDICT_PATHS) and path.endswith(".md") for path in self.paths)


def git(root: Path, *arguments: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        text=True,
        input=stdin,
        timeout=120,
    )


def requires_git(root: Path, *arguments: str) -> str:
    result = git(root, *arguments)
    if result.returncode != 0:
        print(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return result.stdout


BARE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def normalize_instant(value: str) -> str:
    """Pin a bare date to midnight.

    `git log --since=2026-11-10` uses approxidate, which keeps the *current*
    time of day for a date without a time: run in the evening it silently drops
    the first 18 hours of the window. Always pass an explicit midnight.
    """
    return f"{value} 00:00:00" if BARE_DATE.match(value) else value


def resolve_integration(root: Path, explicit: str | None) -> str:
    candidates = (explicit,) if explicit else DEFAULT_INTEGRATION_CANDIDATES
    for candidate in candidates:
        if not candidate:
            continue
        if git(root, "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}").returncode == 0:
            return candidate
    return "HEAD"


def collect_commits(root: Path, since: str, until: str) -> list[Commit]:
    output = requires_git(
        root,
        "log",
        "--all",
        f"--since={normalize_instant(since)}",
        f"--until={normalize_instant(until)}",
        "--date=iso-strict",
        f"--pretty=format:%H{FIELD}%h{FIELD}%cd{FIELD}%ad{FIELD}%an{FIELD}%P{FIELD}%s{RECORD}",
    )
    commits: list[Commit] = []
    for record in output.split(RECORD):
        record = record.strip("\n")
        if not record:
            continue
        sha, short, date, author_date, author, parents, subject = record.split(FIELD, 6)
        commits.append(
            Commit(
                sha=sha,
                short=short,
                date=datetime.fromisoformat(date),
                author_date=datetime.fromisoformat(author_date),
                author=author,
                subject=subject,
                parents=parents.split() if parents.strip() else [],
            )
        )
    commits.sort(key=lambda commit: commit.date)
    return commits


def fill_files(root: Path, commits: list[Commit]) -> None:
    for commit in commits:
        if commit.is_merge:
            arguments = ("diff", "--numstat", commit.parents[0], commit.sha)
        else:
            arguments = ("show", "--numstat", "--format=", commit.sha)
        result = git(root, *arguments)
        if result.returncode != 0:
            continue
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            added, deleted, path = parts
            try:
                added_count = int(added) if added.isdigit() else 0
                deleted_count = int(deleted) if deleted.isdigit() else 0
            except ValueError:
                continue
            commit.files.append((path, added_count, deleted_count))


def fill_patch_ids(root: Path, commits: list[Commit], limit: int) -> None:
    candidates = [commit for commit in commits if not commit.is_merge and commit.files]
    if len(candidates) > limit:
        print(
            f"note: {len(candidates)} commits have a diff; computing patch-ids for the "
            f"first {limit} only (raise --max-patch-ids or pass --skip-patch-ids)",
            file=sys.stderr,
        )
        candidates = candidates[:limit]
    for commit in candidates:
        diff = git(root, "show", "--pretty=format:", "--no-renames", commit.sha)
        if diff.returncode != 0 or not diff.stdout.strip():
            continue
        result = git(root, "patch-id", "--stable", stdin=diff.stdout)
        if result.returncode != 0 or not result.stdout.strip():
            continue
        commit.patch_id = result.stdout.split()[0]


def rework(commit: Commit) -> bool:
    return not commit.is_merge and bool(REWORK_SUBJECT.match(commit.subject))


def corrective(commit: Commit) -> bool:
    if commit.is_merge:
        return False  # a PR branch name can contain "correction" and mean nothing
    subject = commit.subject
    return bool(
        CORRECTIVE_SUBJECT.match(subject)
        or CORRECTIVE_DOC.match(subject)
        or CORRECTIVE_TOOL.match(subject)
    )


def decision_change_candidate(commit: Commit) -> bool:
    if commit.is_merge:
        return False
    return commit.touches_verdict_doc and bool(DECISION_WORDS.search(commit.subject))


def section_corrective(commits: list[Commit], integration: str, root: Path) -> list[dict]:
    rows: list[dict] = []
    for commit in commits:
        if not corrective(commit):
            continue
        rows.append(
            {
                "commit": commit.short,
                "date": commit.date.strftime("%m-%d %H:%M"),
                "author": commit.author,
                "subject": commit.subject,
                "kind": "docs" if commit.touches_verdict_doc and not _has_code(commit) else "code",
                "files": [f"{path} (+{added}/-{deleted})" for path, added, deleted in commit.files][:8],
                "file_count": len(commit.files),
                "landed": is_ancestor(root, commit.sha, integration),
            }
        )
    return rows


def _has_code(commit: Commit) -> bool:
    return any(
        path.endswith((".rs", ".toml", ".metal", ".c", ".h", ".py", ".sh"))
        for path in commit.paths
    )


def section_patch_ids(commits: list[Commit]) -> list[dict]:
    groups: dict[str, list[Commit]] = collections.defaultdict(list)
    for commit in commits:
        if commit.patch_id:
            groups[commit.patch_id].append(commit)
    rows: list[dict] = []
    for patch_id, members in groups.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda commit: commit.date)
        first, last = members[0], members[-1]
        same_author_instant = (
            len({member.author_date.strftime("%Y-%m-%d %H:%M") for member in members}) == 1
        )
        rows.append(
            {
                "patch_id": patch_id[:12],
                "kind": "replay" if same_author_instant else "duplicate-landing",
                "count": len(members),
                "commits": [
                    {
                        "commit": commit.short,
                        "date": commit.date.strftime("%m-%d %H:%M"),
                        "subject": commit.subject,
                    }
                    for commit in members
                ],
                "files": [path for path, _added, _deleted in first.files][:6],
                "insertions": sum(added for _path, added, _deleted in first.files),
                "span_hours": round((last.date - first.date).total_seconds() / 3600, 1),
                "author_date": first.author_date.strftime("%m-%d %H:%M"),
            }
        )
    rows.sort(key=lambda row: row["insertions"], reverse=True)
    return rows


def section_churn(commits: list[Commit]) -> list[dict]:
    counts: collections.Counter[str] = collections.Counter()
    corrective_counts: collections.Counter[str] = collections.Counter()
    additions: collections.Counter[str] = collections.Counter()
    for commit in commits:
        for path, added, _deleted in commit.files:
            counts[path] += 1
            additions[path] += added
            if corrective(commit):
                corrective_counts[path] += 1
    rows = [
        {
            "path": path,
            "commits": total,
            "corrective": corrective_counts[path],
            "insertions": additions[path],
            "kind": _path_kind(path),
        }
        for path, total in counts.items()
    ]
    rows.sort(key=lambda row: (row["corrective"], row["commits"], row["insertions"]), reverse=True)
    return rows


def _path_kind(path: str) -> str:
    if path.startswith(("docs/mario-opt/",)):
        return "verdict-ledger"
    if path.startswith(("doc/", "docs/")):
        return "doc"
    if path.endswith(".toml"):
        return "manifest"
    if path.endswith(".md"):
        return "doc"
    return "code"


MIN_INTERVAL_SECONDS = 60


def data_quality(commits: list[Commit]) -> dict:
    """Flag windows whose timestamps cannot support interval reasoning.

    A history that was bulk-imported or replayed carries many commits with one
    identical timestamp; every gap-based signal (repeat repairs, cascades) then
    reads as "the same minute" and is noise. Surface that before anything else.
    """
    buckets: collections.Counter[str] = collections.Counter(
        commit.date.strftime("%Y-%m-%d %H:%M") for commit in commits
    )
    clusters = [
        {"minute": minute, "commits": count}
        for minute, count in buckets.most_common(5)
        if count >= 10
    ]
    warnings: list[str] = []
    if clusters:
        warnings.append(
            "same-instant clusters present (bulk import or replay): interval-based "
            "sections (D, D2) are unreliable in this window"
        )
    if commits and sum(1 for commit in commits if commit.is_merge) == 0:
        warnings.append(
            "no merge commits in this window: section F cannot observe a merge, and "
            "'landed' means reachable from the integration ref, not reviewed"
        )
    return {"same_instant_clusters": clusters, "warnings": warnings}


def section_chains(commits: list[Commit], window_hours: float) -> list[dict]:
    by_file: dict[str, list[Commit]] = collections.defaultdict(list)
    for commit in commits:
        if corrective(commit):
            for path in commit.paths:
                by_file[path].append(commit)
    rows: list[dict] = []
    for path, touched in by_file.items():
        if len(touched) < 2:
            continue
        touched.sort(key=lambda commit: commit.date)
        for first, second in zip(touched, touched[1:]):
            gap = (second.date - first.date).total_seconds()
            if gap > window_hours * 3600:
                continue
            if gap < MIN_INTERVAL_SECONDS:
                continue  # same-instant replay, not a second repair
            if first.author_date == second.author_date:
                continue  # one authored change landed twice, not a repeated repair
            gap /= 3600
            rows.append(
                {
                    "path": path,
                    "gap_minutes": round(gap * 60),
                    "from": f"{first.short} {first.subject[:60]}",
                    "to": f"{second.short} {second.subject[:60]}",
                }
            )
    rows.sort(key=lambda row: row["gap_minutes"])
    return rows


def section_cascades(commits: list[Commit], window_hours: float) -> list[dict]:
    """Attribute each corrective commit to the newest commit it repairs.

    A repair is attributed to the most recent non-corrective commit before it
    that touches one of the same files. Two or more repairs sharing one
    attribution is a cascade: one bad commit paid for more than once (the
    `ff4a4afe` -> #82 / #83 pattern in the 2026-11 retro).
    """
    attributed: dict[str, list[Commit]] = collections.defaultdict(list)
    by_offender: dict[str, Commit] = {}
    for commit in commits:
        if not corrective(commit):
            continue
        mine = set(commit.paths)
        if not mine:
            continue
        offenders = [
            candidate
            for candidate in commits
            if candidate.date < commit.date
            and MIN_INTERVAL_SECONDS
            <= (commit.date - candidate.date).total_seconds()
            <= window_hours * 3600
            and candidate.author_date != commit.author_date
            and not candidate.is_merge
            and not corrective(candidate)
            and mine & set(candidate.paths)
        ]
        if not offenders:
            continue
        offender = offenders[-1]
        attributed[offender.sha].append(commit)
        by_offender[offender.sha] = offender
    rows: list[dict] = []
    for sha, repairs in attributed.items():
        if len(repairs) < 2:
            continue
        offender = by_offender[sha]
        repairs.sort(key=lambda commit: commit.date)
        rows.append(
            {
                "offending_commit": offender.short,
                "offending_subject": offender.subject,
                "date": offender.date.strftime("%m-%d %H:%M"),
                "repairs": [
                    {
                        "commit": repair.short,
                        "minutes_after": round(
                            (repair.date - offender.date).total_seconds() / 60
                        ),
                        "subject": repair.subject,
                    }
                    for repair in repairs
                ],
            }
        )
    rows.sort(key=lambda row: row["repairs"][0]["minutes_after"])
    return rows


_REACHABLE: dict[str, set[str]] = {}


def reachable(root: Path, integration: str) -> set[str]:
    """All commits reachable from a ref, in one `rev-list` call.

    `merge-base --is-ancestor` costs a process per query: 650 of them were 19 of
    the 35 seconds the scan spent in a 110-commit window during validation.
    """
    if integration not in _REACHABLE:
        result = git(root, "rev-list", integration)
        _REACHABLE[integration] = (
            set(result.stdout.split()) if result.returncode == 0 else set()
        )
    return _REACHABLE[integration]


def is_ancestor(root: Path, sha: str, integration: str) -> bool:
    return sha in reachable(root, integration)


def section_unlanded(root: Path, commits: list[Commit], integration: str, limit: int = 12) -> dict:
    unlanded = [commit for commit in commits if not is_ancestor(root, commit.sha, integration)]
    files: collections.Counter[str] = collections.Counter()
    last_touch: dict[str, Commit] = {}
    for commit in commits:  # chronological, so the last write wins
        for path in commit.paths:
            last_touch[path] = commit
    for path, commit in last_touch.items():
        if not is_ancestor(root, commit.sha, integration):
            files[path] += 1
    rows: list[dict] = []
    squashed: list[dict] = []
    stranded: list[Commit] = []
    bodies = landed_bodies(root, integration)
    for commit in unlanded:
        # A squash-merged PR leaves its individual commits un-ancestors while the
        # squash body quotes their subjects. Reporting those as "stranded" would
        # be wrong by a wide margin (88 % in one measured window).
        squashed_into = squash_body_contains(commit.subject, bodies)
        if squashed_into:
            squashed.append(
                {
                    "commit": commit.short,
                    "subject": commit.subject,
                    "squashed_into": squashed_into,
                }
            )
        else:
            stranded.append(commit)
    for commit in stranded[:limit]:
        branches = requires_git(root, "branch", "-a", "--contains", commit.sha).strip().splitlines()
        rows.append(
            {
                "commit": commit.short,
                "date": commit.date.strftime("%m-%d %H:%M"),
                "subject": commit.subject,
                "branches": [branch.strip().lstrip("* ").strip() for branch in branches][:4],
            }
        )
    stranded_files = [
        path for path in sorted(files) if last_touch[path] in stranded
    ]
    return {
        "integration_ref": integration,
        "unlanded_commits": len(unlanded),
        "stranded_commits": len(stranded),
        "squashed_commits": len(squashed),
        "unlanded_files": stranded_files,
        "squashed_examples": squashed[:limit],
        "examples": rows,
    }


def landed_bodies(root: Path, integration: str, limit: int = 3000) -> str:
    """Return every landed commit body as one searchable blob.

    Squash detection must not spawn a `git log` per unlanded commit: doing that
    for 52 commits over a 1,300-commit history dominated the scan (107 s -> 153 s
    in validation). One call plus substring search is enough.
    """
    result = git(root, "log", integration, f"-n{limit}", "--format=%B%x1e")
    if result.returncode != 0:
        return ""
    return result.stdout


def squash_body_contains(subject: str, bodies: str) -> str | None:
    subject = subject.strip()
    if not subject or len(subject) < 12:
        return None  # a short subject matches by accident
    if subject not in bodies:
        return None
    for record in bodies.split("\x1e"):
        if subject in record:
            first_line = record.strip().splitlines()[0] if record.strip() else ""
            return first_line[:72]
    return None


def section_merge_drops(root: Path, commits: list[Commit], per_merge_cap: int = 60) -> list[dict]:
    """Find side-branch changes that a merge silently discarded.

    Only non-conflicting cases are reported: the side branch changed the file
    relative to the merge base, the first parent did not, and the merge result
    still equals the first parent. Anything the first parent also changed is a
    conflict resolution and needs a human, not this heuristic.
    """
    rows: list[dict] = []
    for commit in commits:
        if not commit.is_merge:
            continue
        left, right = commit.parents[0], commit.parents[1]
        base_result = git(root, "merge-base", left, right)
        if base_result.returncode != 0 or not base_result.stdout.strip():
            continue
        base = base_result.stdout.strip()
        side_changes = git(root, "diff", "--name-only", base, right)
        if side_changes.returncode != 0:
            continue
        for path in side_changes.stdout.splitlines()[:per_merge_cap]:
            merged = blob(root, commit.sha, path)
            left_blob = blob(root, left, path)
            right_blob = blob(root, right, path)
            base_blob = blob(root, base, path)
            if merged is None or right_blob == base_blob:
                continue  # file removed on both sides, or untouched by the side
            if left_blob != base_blob:
                continue  # both sides changed it: conflict resolution, not a drop
            if merged == left_blob:
                rows.append(
                    {
                        "merge": commit.short,
                        "path": path,
                        "dropped": f"took {left[:8]} / {base[:8]} over {right[:8]}",
                    }
                )
    return rows


def blob(root: Path, revision: str, path: str) -> str | None:
    result = git(root, "rev-parse", f"{revision}:{path}")
    return result.stdout.strip() if result.returncode == 0 else None


def section_dangling(root: Path, commits: list[Commit], integration: str) -> list[dict]:
    """Find a deleted top-level directory that surviving files still reference.

    A gate, script or document that points at a deleted tree stays green while
    answering about nothing. One measured window deleted 1,733 files under a
    crate whose check script kept printing "passed" for 19 days; no keyword-based
    section could see it. Only directories that are absent from the integration
    ref are reported, because a file moved inside a living directory is a rename,
    not a dangling reference.
    """
    deleted: set[str] = set()
    for commit in commits:
        for path, _added, removed in commit.files:
            if removed <= 0:
                continue
            candidate = path.split("=>")[0].strip().rstrip("}") if "=>" in path else path
            if candidate:
                deleted.add(candidate)
    if not deleted:
        return []

    deleted = missing_paths(root, integration, sorted(deleted))
    if not deleted:
        return []

    prefixes: dict[str, list[str]] = collections.defaultdict(list)
    for path in deleted:
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] in ("crates", "doc", "docs", "src"):
            prefix = "/".join(parts[:2])
        elif len(parts) >= 2:
            prefix = parts[0]
        else:
            prefix = path
        prefixes[prefix].append(path)

    gone = [prefix for prefix in prefixes if not exists_at(root, integration, prefix)]
    rows: list[dict] = []
    for prefix in sorted(gone, key=lambda item: -len(prefixes[item]))[:8]:
        hit = git(root, "grep", "-l", "--fixed-strings", "-e", f"{prefix}/", integration)
        if hit.returncode != 0:
            continue
        referencing: set[str] = set()
        for line in hit.stdout.splitlines():
            if ":" not in line:
                continue
            _revision, _, path = line.partition(":")
            if path and path not in deleted:
                referencing.add(path)
        if not referencing:
            continue
        rows.append(
            {
                "deleted_prefix": prefix,
                "deleted_files": len(prefixes[prefix]),
                "referencing_files": sorted(referencing)[:10],
                "reference_count": len(referencing),
            }
        )
    rows.sort(key=lambda row: row["deleted_files"], reverse=True)
    return rows


def exists_at(root: Path, revision: str, path: str) -> bool:
    return git(root, "cat-file", "-e", f"{revision}:{path}").returncode == 0


def missing_paths(root: Path, revision: str, paths: list[str]) -> set[str]:
    """Batch existence check: one `cat-file --batch-check` for many paths.

    A window can delete thousands of files; spawning one process per path turned
    a 25 s scan into a 107 s one during validation.
    """
    candidates = [path for path in paths if path and "\n" not in path]
    if not candidates:
        return set()
    stdin = "".join(f"{revision}:{path}\n" for path in candidates)
    result = git(root, "cat-file", "--batch-check", stdin=stdin)
    if result.returncode != 0:
        return {path for path in candidates if not exists_at(root, revision, path)}
    lines = result.stdout.splitlines()
    if len(lines) != len(candidates):
        return {path for path in candidates if not exists_at(root, revision, path)}
    return {path for path, line in zip(candidates, lines) if line.endswith(" missing")}


def render_markdown(result: dict) -> str:
    lines: list[str] = []
    window = result["window"]
    lines.append(f"# Retro scan — {window['since']} .. {window['until']}")
    lines.append("")
    lines.append(
        f"Generated by `scripts/retro_scan.py` at {result['generated_at']}. "
        f"Integration ref: `{result['unlanded']['integration_ref']}`. Observations only; "
        "classification and root causes are the reviewer's job."
    )
    lines.append("")
    lines.append(f"- commits in window: **{window['commits']}** "
                 f"({window['merges']} merges, {window['non_merges']} non-merge, "
                 f"{window['authors']} authors)")
    lines.append(f"- rebase rework commits: **{len(result['rework'])}**")
    lines.append(f"- corrective-shaped commits: **{len(result['corrective'])}** "
                 f"({sum(1 for row in result['corrective'] if row['kind'] == 'docs')} docs, "
                 f"{sum(1 for row in result['corrective'] if row['kind'] == 'code')} code)")
    lines.append(f"- decision-change candidates: **{len(result['decision_changes'])}**")
    lines.append(f"- patches landed more than once: **{len(result['patch_ids'])}** groups")
    lines.append(
        f"- same-file repeat-repair chains (<{result['chain_window_hours']:g}h): "
        f"**{len(result['chains'])}**"
    )
    lines.append(f"- unlanded commits vs `{result['unlanded']['integration_ref']}`: "
                 f"**{result['unlanded']['unlanded_commits']}**, "
                 f"unlanded files: **{len(result['unlanded']['unlanded_files'])}**")
    lines.append(f"- cascades (one offender, N repairs): **{len(result['cascades'])}**")
    lines.append(f"- merge drops: **{len(result['merge_drops'])}**")
    lines.append(f"- deleted code still referenced: **{len(result['dangling'])}** prefixes")
    lines.append("")
    warnings = result["data_quality"]["warnings"]
    clusters = result["data_quality"]["same_instant_clusters"]
    if clusters:
        lines.append("Same-instant clusters (evidence-quality warning):")
        for cluster in clusters:
            lines.append(f"- {cluster['commits']} commits at `{cluster['minute']}`")
        lines.append("")
    if warnings:
        for warning in warnings:
            lines.append(f"> **Warning:** {warning}")
        lines.append("")

    lines.append("## A. Corrective commits")
    lines.append("")
    if result["corrective"]:
        lines.append("| commit | date | kind | subject | files | landed |")
        lines.append("|---|---|---|---|---|---|")
        for row in result["corrective"]:
            files = "<br>".join(row["files"][:4]) or "—"
            landed = "yes" if row["landed"] else "**no**"
            lines.append(
                f"| `{row['commit']}` | {row['date']} | {row['kind']} | {row['subject']} "
                f"| {files} | {landed} |"
            )
    else:
        lines.append("_none matched the heuristic_")
    lines.append("")

    lines.append("## A3. Rebase rework (re-applied work, not a repair)")
    lines.append("")
    if result["rework"]:
        lines.append("| commit | date | files | insertions | landed | subject |")
        lines.append("|---|---|---:|---:|---|---|")
        for row in result["rework"]:
            landed = "yes" if row["landed"] else "**no**"
            lines.append(
                f"| `{row['commit']}` | {row['date']} | {row['files']} | {row['insertions']} "
                f"| {landed} | {row['subject']} |"
            )
    else:
        lines.append("_none_")
    lines.append("")

    lines.append("## A2. Decision-change candidates (reversals the keywords miss)")
    lines.append("")
    if result["decision_changes"]:
        lines.append("| commit | date | subject |")
        lines.append("|---|---|---|")
        for row in result["decision_changes"]:
            lines.append(f"| `{row['commit']}` | {row['date']} | {row['subject']} |")
    else:
        lines.append("_none_")
    lines.append("")

    lines.append("## B. Patch-id duplicates")
    lines.append("")
    if result["patch_ids"]:
        lines.append("Every row is a patch that landed more than once. `duplicate-landing` means "
                     "it was written twice (distinct author dates); `replay` means one authoring "
                     "re-applied to another base (identical author date) — usually housekeeping, "
                     "but check that the second landing did not resurrect a superseded state.")
        lines.append("")
        lines.append("| kind | patch | copies | insertions | span (h) | files | commits |")
        lines.append("|---|---|---|---|---|---|---|")
        for row in result["patch_ids"]:
            commits = "<br>".join(
                f"`{member['commit']}` {member['date']}" for member in row["commits"]
            )
            lines.append(
                f"| {row['kind']} | `{row['patch_id']}` | {row['count']} | {row['insertions']} "
                f"| {row['span_hours']} | {', '.join(row['files'][:3])} | {commits} |"
            )
    else:
        lines.append("_none_")
    lines.append("")

    lines.append("## C. Churn ranking (top 15 by corrective touches, then commits)")
    lines.append("")
    lines.append("Counts include every ref, so a change replayed on another branch counts twice; "
                 "compare with section B before reading it as rework.")
    lines.append("")
    lines.append("| file | kind | commits | corrective | insertions |")
    lines.append("|---|---|---:|---:|---:|")
    for row in result["churn"][:15]:
        lines.append(
            f"| `{row['path']}` | {row['kind']} | {row['commits']} | {row['corrective']} "
            f"| {row['insertions']} |"
        )
    lines.append("")

    lines.append("## D. Fix-on-fix chains")
    lines.append("")
    if result["chains"]:
        lines.append("| gap (min) | file | first | second |")
        lines.append("|---:|---|---|---|")
        for row in result["chains"]:
            lines.append(f"| {row['gap_minutes']} | `{row['path']}` | {row['from']} | {row['to']} |")
    else:
        lines.append("_none within the window threshold_")
    lines.append("")

    lines.append("## D2. Cascades (one offending commit repaired more than once)")
    lines.append("")
    if result["cascades"]:
        lines.append("| offending commit | date | repairs |")
        lines.append("|---|---|---|")
        for row in result["cascades"]:
            repairs = "<br>".join(
                f"`{repair['commit']}` +{repair['minutes_after']}min {repair['subject'][:48]}"
                for repair in row["repairs"]
            )
            lines.append(
                f"| `{row['offending_commit']}` {row['offending_subject'][:50]} "
                f"| {row['date']} | {repairs} |"
            )
    else:
        lines.append("_none: no corrective commit shares an offending commit_")
    lines.append("")

    lines.append("## E. Unlanded work")
    lines.append("")
    lines.append(
        f"Integration ref: `{result['unlanded']['integration_ref']}`. "
        f"{result['unlanded']['unlanded_commits']} in-window commits are not ancestors of it: "
        f"**{result['unlanded']['stranded_commits']} stranded**, "
        f"{result['unlanded']['squashed_commits']} landed inside a squash commit "
        f"(their subject appears in a landed commit's body)."
    )
    lines.append("")
    if result["unlanded"]["unlanded_files"]:
        lines.append("Files whose latest in-window write is unlanded:")
        lines.append("")
        for path in result["unlanded"]["unlanded_files"][:40]:
            lines.append(f"- `{path}`")
        lines.append("")
    if result["unlanded"]["examples"]:
        lines.append("| commit | date | branches | subject |")
        lines.append("|---|---|---|---|")
        for row in result["unlanded"]["examples"]:
            branches = ", ".join(f"`{branch}`" for branch in row["branches"]) or "—"
            lines.append(
                f"| `{row['commit']}` | {row['date']} | {branches} | {row['subject']} |"
            )
    lines.append("")

    lines.append("## F. Merge drops")
    lines.append("")
    if result["merge_drops"]:
        lines.append("| merge | path | observation |")
        lines.append("|---|---|---|")
        for row in result["merge_drops"]:
            lines.append(f"| `{row['merge']}` | `{row['path']}` | {row['dropped']} |")
    elif result["window"]["merges"] == 0:
        lines.append("_no merge commits in this window: section F cannot observe anything_")
    else:
        lines.append("_none: every side-branch change appears in its merge result_")
    lines.append("")

    lines.append("## G. Deleted code still referenced")
    lines.append("")
    if result["dangling"]:
        lines.append("| deleted prefix | files deleted | still referenced by | count |")
        lines.append("|---|---:|---|---:|")
        for row in result["dangling"]:
            refs = ", ".join(f"`{path}`" for path in row["referencing_files"][:4])
            lines.append(
                f"| `{row['deleted_prefix']}` | {row['deleted_files']} | {refs} "
                f"| {row['reference_count']} |"
            )
        lines.append("")
        lines.append("These directories are absent from the integration ref but are still named by "
                     "surviving files: a gate or document answering about nothing. Delete or "
                     "retarget the reference in the same change that deletes the target.")
    else:
        lines.append("_none: no surviving file references a path deleted in this window_")
    lines.append("")

    lines.append("## Reviewer's job (not in this scan)")
    lines.append("")
    lines.append("- Classify intent: repair / correction-of-claim / reversal / restore / new work.")
    lines.append("- Reconstruct each wrong claim's lifetime and the measurement error behind it.")
    lines.append("- Decide the durable owner for each prevention (rule, automation, skill, or none).")
    lines.append("- Validate every new guard against the historical tree it claims to catch.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, help="window start, e.g. 2026-11-10")
    parser.add_argument("--until", required=True, help="window end (exclusive), e.g. 2026-11-18")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--integration",
        help="ref that counts as landed (default: HEAD, i.e. work stranded relative to"
        " the tree you are reviewing; pass origin/main for a release audit)",
    )
    parser.add_argument("--out", type=Path, help="directory for scan.md and scan.json")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--chain-hours", type=float, default=24.0,
                        help="max gap for a same-file repeat-repair chain (default: 24)")
    parser.add_argument("--cascade-hours", type=float, default=24.0,
                        help="max distance between an offending commit and its repairs (default: 24)")
    parser.add_argument("--max-patch-ids", type=int, default=250,
                        help="cap patch-id computation (default: 250 commits)")
    parser.add_argument("--skip-patch-ids", action="store_true",
                        help="skip the patch-id collector (it is the slowest)")
    parser.add_argument("--skip-merge-drops", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    if git(root, "rev-parse", "--git-dir").returncode != 0:
        print(f"not a git repository: {root}", file=sys.stderr)
        return 2

    integration = resolve_integration(root, args.integration)
    commits = collect_commits(root, args.since, args.until)
    fill_files(root, commits)
    if not args.skip_patch_ids:
        fill_patch_ids(root, commits, args.max_patch_ids)

    result: dict = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "window": {
            "since": args.since,
            "until": args.until,
            "commits": len(commits),
            "merges": sum(1 for commit in commits if commit.is_merge),
            "non_merges": sum(1 for commit in commits if not commit.is_merge),
            "authors": len({commit.author for commit in commits}),
        },
        "chain_window_hours": args.chain_hours,
        "data_quality": data_quality(commits),
        "corrective": section_corrective(commits, integration, root),
        "rework": [
            {
                "commit": commit.short,
                "date": commit.date.strftime("%m-%d %H:%M"),
                "author": commit.author,
                "subject": commit.subject,
                "insertions": sum(added for _path, added, _removed in commit.files),
                "files": len(commit.files),
                "landed": is_ancestor(root, commit.sha, integration),
            }
            for commit in commits
            if rework(commit)
        ],
        "decision_changes": [
            {
                "commit": commit.short,
                "date": commit.date.strftime("%m-%d %H:%M"),
                "subject": commit.subject,
            }
            for commit in commits
            if decision_change_candidate(commit)
        ],
        "patch_ids": [] if args.skip_patch_ids else section_patch_ids(commits),
        "churn": section_churn(commits),
        "chains": section_chains(commits, args.chain_hours),
        "cascades": section_cascades(commits, args.cascade_hours),
        "unlanded": section_unlanded(root, commits, integration),
        "merge_drops": [] if args.skip_merge_drops else section_merge_drops(root, commits),
        "dangling": section_dangling(root, commits, integration),
    }

    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    markdown = render_markdown(result)

    if args.out:
        out = args.out if args.out.is_absolute() else root / args.out
        out.mkdir(parents=True, exist_ok=True)
        (out / "scan.json").write_text(payload)
        (out / "scan.md").write_text(markdown)
        print(f"wrote {out / 'scan.md'} and {out / 'scan.json'}")
    print(markdown if args.format == "markdown" else payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
