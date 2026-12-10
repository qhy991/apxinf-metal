#!/usr/bin/env bash
# Read-only audit of the branch namespace against doc/branch-convention.md.
# Prints findings and the command for each. Deletes nothing.
#
#   scripts/branch-audit.sh [--stale-days N] [--local] [--no-network]
#
#   --stale-days N  report a wip branch untouched for N days (default 30)
#   --local         audit local branches instead of origin's heads
#   --no-network    skip the PR check, which needs git ls-remote and a fetch
set -u

stale_days=30
scope=remote
network=1
while [ $# -gt 0 ]; do
  case "$1" in
    --stale-days) stale_days=$2; shift 2 ;;
    --local) scope=local; shift ;;
    --no-network) network=0; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

root=$(git rev-parse --show-toplevel) || exit 1
cd "$root"

lanes_file=doc/lanes.tsv
[ -f "$lanes_file" ] || { echo "missing $lanes_file" >&2; exit 1; }

lane_names=$(awk '!/^#/ && NF>=2 {print $1}' "$lanes_file")
lane_branches=$(awk '!/^#/ && NF>=2 {print $2}' "$lanes_file")

case "$scope" in
  remote)
    # --prune, or branches deleted on origin stay in the candidate list forever.
    [ "$network" = 1 ] && git fetch -q --prune origin '+refs/heads/*:refs/remotes/origin/*' 2>/dev/null
    candidates=$(git for-each-ref --format='%(refname)' refs/remotes/origin/ \
      | sed 's|^refs/remotes/origin/||' | grep -vx 'HEAD' | sort)
    own_ref() { echo "refs/remotes/origin/$1"; }
    ;;
  local)
    candidates=$(git for-each-ref --format='%(refname)' refs/heads/ \
      | sed 's|^refs/heads/||' | sort)
    own_ref() { echo "refs/heads/$1"; }
    ;;
esac
tip_of() { git rev-parse "$(own_ref "$1")^{commit}" 2>/dev/null; }

# Refs that can hold a commit. Audit scaffolding is excluded: a commit that only
# it holds is still unique to the branch under audit.
git for-each-ref --format='%(refname)' \
  | grep -v '^refs/haiyan-scratch/' | grep -v '^refs/prmerge/' > /tmp/.branch-audit-holders || true

# unique_commits <branch>: commits reachable from its tip that no other ref
# holds. The branch's own ref is removed first, or every branch would read 0.
# Negation goes on stdin as a ^ prefix; --not does not reach stdin entries.
unique_commits() {
  grep -vxF "$(own_ref "$1")" /tmp/.branch-audit-holders \
    | sed 's/^/^/' \
    | git rev-list "$(tip_of "$1")" --stdin 2>/dev/null | wc -l | tr -d ' '
}

: > /tmp/.branch-audit-lsr; : > /tmp/.branch-audit-open; : > /tmp/.branch-audit-base

# pr_of <sha>: PR numbers whose head is that commit, in any state. No spaces, so
# a note can be appended to a branch name and still be one word.
pr_of() { awk -v s="$1" '$2 ~ /\/head$/ && $1 == s {n=$2; sub(/^refs\/pull\//,"",n); sub(/\/head$/,"",n); r=r"#"n","} END{if(r) printf "[PR%s]", substr(r,1,length(r)-1)}' /tmp/.branch-audit-lsr; }
open_pr_of() { awk -v s="$1" '
  NR==FNR { open[$1]=1; next }
  $2 ~ /\/head$/ && $1 == s { n=$2; sub(/^refs\/pull\//,"",n); sub(/\/head$/,"",n); if (n in open) r=r"#"n"," }
  END { if (r) printf "%s", substr(r,1,length(r)-1) }
' /tmp/.branch-audit-open /tmp/.branch-audit-lsr; }
base_of_tip() { awk -v s="$1" '$1 == s {print "yes"; exit}' /tmp/.branch-audit-base; }

open_pr_note="PR check: skipped (--no-network)"
if [ "$network" = 1 ]; then
  lsr=$(git ls-remote origin 'refs/pull/*/head' 'refs/pull/*/merge' 2>/dev/null || true)
  if [ -n "$lsr" ]; then
    echo "$lsr" > /tmp/.branch-audit-lsr
    echo "$lsr" | awk '$2 ~ /\/merge$/ {n=$2; sub(/^refs\/pull\//,"",n); sub(/\/merge$/,"",n); print n}' > /tmp/.branch-audit-open
    open_pr_note="open PRs: $(tr '\n' ' ' < /tmp/.branch-audit-open)"
    # A PR's base is the first parent of its merge commit, and GitHub protects
    # no ref for it: deleting a base branch closes the PR.
    refspecs=""
    while read -r n; do [ -n "$n" ] && refspecs="$refspecs +refs/pull/$n/merge:refs/prmerge/$n"; done < /tmp/.branch-audit-open
    if [ -n "$refspecs" ]; then
      git fetch -q origin $refspecs 2>/dev/null
      for r in $(git for-each-ref --format='%(refname)' refs/prmerge/); do
        git log -1 --format=%P "$r" 2>/dev/null | cut -d' ' -f1
      done | sort -u | grep -v '^$' > /tmp/.branch-audit-base
    fi
  else
    open_pr_note="PR check: git ls-remote failed"
  fi
fi

is_protected() {
  [ "$1" = main ] && return 0
  echo "$lane_branches" | grep -qxF "$1" && return 0
  [ -n "$(open_pr_of "$(tip_of "$1")")" ] && return 0
  [ -n "$(base_of_tip "$(tip_of "$1")")" ] && return 0
  return 1
}

zero_unique=""; archived=""; stale_wip=""; bad_names=""; untagged=""
protected_prs=""; protected_bases=""
now=$(date +%s)
for b in $candidates; do
  tip=$(tip_of "$b") || continue
  if is_protected "$b"; then
    case "$b" in main) ;; *)
      if [ -n "$(open_pr_of "$tip")" ]; then protected_prs="$protected_prs $b($(open_pr_of "$tip"))"
      elif [ -n "$(base_of_tip "$tip")" ]; then protected_bases="$protected_bases $b"
      fi ;;
    esac
    continue
  fi

  if git rev-parse -q --verify "refs/tags/attic/$b" >/dev/null 2>&1; then
    archived="$archived $b"
    continue
  fi

  note=$(pr_of "$tip")

  n=$(unique_commits "$b")
  if [ "$n" = 0 ]; then
    zero_unique="$zero_unique ${b}${note}"
    continue
  fi

  case "$b" in wip/*) ;; *) bad_names="$bad_names $b" ;; esac

  age=$(( (now - $(git log -1 --format=%ct "$tip" 2>/dev/null || echo "$now")) / 86400 ))
  if [ "$n" -le 2 ] || [ "$age" -gt "$stale_days" ]; then
    untagged="$untagged ${b}(n=${n},age=${age}d)${note}"
  fi
  case "$b" in wip/*) [ "$age" -gt "$stale_days" ] && stale_wip="$stale_wip $b(age=${age}d)" ;; esac
done

say() { printf '\n%s\n' "$1"; }
count() { printf '%s' "$1" | wc -w | tr -d ' '; }

echo "branch-audit  scope=$scope  lanes=$(count "$lane_names")  branches=$(echo "$candidates" | wc -l | tr -d ' ')"
echo "$open_pr_note"

say "Protected, left alone:"
printf '  main\n'
cand_padded=" $(echo "$candidates" | tr '\n' ' ') "
for b in $lane_branches; do
  case "$cand_padded" in *" $b "*) printf '  lane     %s\n' "$b" ;; esac
done
for b in $protected_prs; do printf '  pr head  %s\n' "$b"; done
for b in $protected_bases; do printf '  pr base  %s\n' "$b"; done
echo
echo "  A pr base is why this script fetches refs/pull/*/merge: GitHub protects"
echo "  no ref for it, so a base branch reads as deletable and taking it closes"
echo "  the PR. The merge ref gives a base commit, not a branch, so every branch"
echo "  at that commit is protected: that saved APXInf-Contest-2026 (PR #5's) and"
echo "  over-protected feat/apxinf-io, which merely shared main's tip."

n=$(count "$zero_unique")
say "No unique commit ($n). Another ref already holds each of their commits, so"
echo "deleting loses no commit. Confirm the survivors still reach every commit"
echo "first; see 'The deletion rule' in doc/branch-convention.md:"
[ "$n" = 0 ] && echo "  none" || for b in $zero_unique; do printf '  git push origin --delete %s\n' "${b%%[*}"; done

n=$(count "$archived")
say "Already archived as a tag and still in refs/heads ($n):"
[ "$n" = 0 ] && echo "  none" || for b in $archived; do printf '  git push origin --delete %s\n' "$b"; done

n=$(count "$untagged")
say "Carries unique commits, no attic tag ($n). Fold the result into the lane, or"
echo "record the negative result, then archive. A trailing [PR#n] means the branch"
echo "heads a PR that is not open; deleting it detaches that PR from its commits:"
[ "$n" = 0 ] && echo "  none" || for b in $untagged; do
  name=${b%%(*}
  printf '  %s\n    git push origin "refs/heads/%s:refs/tags/attic/%s"\n    git push origin --delete %s\n' "$b" "$name" "$name" "$name"
done

n=$(count "$bad_names")
say "Name does not follow the convention ($n). Rename on next touch, not in bulk:"
echo "a rename breaks every checkout that tracks the old name."
[ "$n" = 0 ] && echo "  none" || for b in $bad_names; do printf '  %-46s ->  wip/<lane>/<slug>-%s\n' "$b" "$(date +%Y%m%d)"; done

n=$(count "$stale_wip")
say "wip branches untouched for more than ${stale_days} days ($n):"
[ "$n" = 0 ] && echo "  none" || for b in $stale_wip; do printf '  %s\n' "$b"; done

# A branch audit cannot see either of these, and on 2026-12-10 a finished,
# compiling crate (apxinf-storage, 605 lines) sat uncommitted in a worktree
# while every branch in the repository was accounted for.
say "Work that exists only on this machine:"
found=0
for w in $(git worktree list --porcelain | awk '/^worktree /{print $2}'); do
  [ -d "$w" ] || continue
  n=$(git -C "$w" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
  if [ "${n:-0}" != 0 ]; then
    found=1
    printf '  uncommitted %s entries in %s [%s]\n' "$n" "$w" "$(git -C "$w" rev-parse --abbrev-ref HEAD 2>/dev/null)"
    echo "    git -C $w commit -m 'wip: park <what it is>'   # a commit is the only thing a tag can hold"
  fi
done
while read -r b sha; do
  [ -z "$b" ] && continue
  n=$(git rev-list "$sha" --not --remotes --tags 2>/dev/null | wc -l | tr -d ' ')
  if [ "${n:-0}" != 0 ]; then
    found=1
    printf '  local-only  %-42s %s commits on no remote ref\n' "$b" "$n"
  fi
done < <(git for-each-ref --format='%(refname:short) %(objectname)' refs/heads/)
[ "$found" = 0 ] && echo "  none"

