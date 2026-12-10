# Branch Convention

This repository is worked on by several agents, on several machines, at the
same time. The branch namespace is the only index they share. This convention
keeps that index small enough to read, and makes losing work mechanically
impossible rather than a matter of care.

## The unit of branching is the lane

A **lane** is one model line on one backend. Not one experiment, not one
session, not one machine.

One lane, one long-lived branch. Work on that model and backend lands on the
lane branch. A second branch for the same lane is a mistake, not a variation.

The lanes and their branches are listed in [`lanes.tsv`](lanes.tsv), which
`scripts/branch-audit.sh` reads. Add a lane by adding a row there in the same
change that creates its branch. A lane's branch name is permanent once other
machines track it; renaming a lane branch breaks every checkout that follows
it.

## Long-lived branches

- `main`. Integration and releases. Nothing is developed on it.
- Lane branches. Listed in `lanes.tsv`.

Nothing else is long-lived.

## Short-lived branches

Name them `wip/<lane>/<slug>-<yyyymmdd>`, as in
`wip/lfm3/q4-decode-20261210`.

- `<lane>` is a lane name from `lanes.tsv`.
- `<slug>` names the change, in kebab case.
- The date is when the branch was created, so the oldest work sorts first and
  a date can be reaped without reading every branch.

Two things do not go in the name.

- **A machine or agent id.** `agent/...`, `codex/...`, and a trailing random
  hex (`agent/col-split-m4-75efa182ee73`) made 65% of this fork's branches
  unreadable and unsearchable, and 86 of them carried one or two commits. The
  machine belongs in the commit trailer and the PR body, where it is read once;
  the branch name is read every day.
- **A person or session.** The slug names the change.

## What does not need a branch

A documentation edit, a config change, a version bump, a single review fix:
commit it to the lane. For a change that needs review, the lane branch is
already the review unit.

Do not create `backup/`, `archive/`, `tmp/`, `try/`, or `hotfix/` branches.
Archiving is a tag (below), and the rest are the lane plus a worktree.

## Protected refs

These are never deleted and never renamed, by any process:

- `main`.
- Every lane branch in `lanes.tsv`.
- The head branch and the base branch of every **open** pull request.

Finding the open PR's head is easy. Finding its base is not, and a base branch
is not protected by GitHub: deleting it silently closes the PR. The base is the
first parent of the PR's synthetic merge commit.

```sh
git ls-remote origin 'refs/pull/*/merge'      # the presence of /merge means the PR is open
git fetch origin '+refs/pull/*/merge:refs/prmerge/*'
for r in $(git for-each-ref --format='%(refname)' refs/prmerge/); do
  echo "PR $r base $(git log -1 --format=%P "$r" | cut -d' ' -f1)"
done
```

Run that before any bulk deletion. On 2026-12-10 it stopped
`APXInf-Contest-2026`, PR #5's base, from being deleted.

The recipe yields a base *commit*, and a commit does not name the branch it
belongs to. When several branches sit at it, the honest reading is all of them,
so protect each one. On that same day the ambiguity over-protected
`feat/apxinf-io`, which happened to share main's tip: PR #131's base was `main`
all along, and `feat/apxinf-io` was redundant. Protecting one branch too many
costs a stale name; missing the base closes somebody's pull request.

## The deletion rule

A branch may be deleted only when **both** hold:

1. It is not a protected ref.
2. One of:
   - `git rev-list <tip> --not --all` prints nothing, so the branch has no
     commit that no other ref already holds; or
   - `refs/tags/attic/<name>` points at its tip, so the commit is held by a
     tag.

Condition 2a is a set equality, not an inspection. Deleting every branch that
looks empty at once can still lose commits: three branches in this fork
(`codex/omni-m1760-gemm-tactics`, `codex/omni-m512-packed-qkv-tactic`,
`codex/qwen25-omni-3b-infinigence`) contained only each other and held five
commits nothing else held. Each one read as empty. Check the survivors, not
the branch:

```sh
git rev-list --stdin < <(printf '%s\n' "$(all_heads)") | sort -u | wc -l
git rev-list --stdin < <(printf '%s\n' "$(heads_kept)" main) | sort -u | wc -l
```

The two numbers must match.

## Archiving

Archive with a tag, not a branch, so cold work stays out of `git branch -r`:

```sh
git push origin "refs/heads/<name>:refs/tags/attic/<name>"
git push origin --delete <name>
```

The tag holds the commit and all of its history, so the branch is redundant.
Create the tag and confirm it landed before deleting the branch, never in one
step.

## Reaping

Run `scripts/branch-audit.sh` on a schedule, or before a release. It is
read-only and prints what it finds plus the command for each case. It does not
delete anything.

It also reports work that exists only on the machine it runs on: uncommitted
changes in any worktree, and local branches whose commits are on no remote ref.
Neither is visible to a branch audit, and on 2026-12-10 that gap hid a finished,
compiling crate (`apxinf-storage`, 605 lines) sitting uncommitted in a worktree
while every branch in the repository was accounted for. A tag can only hold a
commit, so parking that work means committing it first.

Reap in this order, and only ever with the deletion rule above satisfied:

1. Branches with no unique commit.
2. `wip/` branches whose experiment has a recorded result: fold the result into
   the lane, or record the negative result in the lane's doc, then archive and
   delete.
3. Superseded branches, whose change is already in the lane. Confirm with
   `git merge-base --is-ancestor <tip> <lane>` before archiving.

## Fold or archive, never discard

When two branches implement the same thing differently, the answer is not to
pick one and delete the other. Fold both into the lane and keep the alternative
behind an `APXINF_*` switch, which is what the switches are for; or archive the
loser with an `attic/` tag and record why it lost. The negative results in this
repository are part of its value.
