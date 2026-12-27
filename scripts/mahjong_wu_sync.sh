#!/usr/bin/env bash
# Recover a prepopulated checkout whose Git metadata lags the files.
# Never replace local files to resolve a collision.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(git symbolic-ref --short HEAD)" == master ]] || { echo "Run on master" >&2; exit 1; }
old=$(git rev-parse HEAD)
git fetch origin master
new=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor "$old" "$new"
if [[ "$old" != a2710ab6609d235d4e1d3c15fdf78d7ae90097cf && "$old" != 54fcf84cc3d484ba0712c56ee1ca74a7aa048d2e ]] || [[ -z "$(git status --porcelain)" ]]; then
    exec git merge --ff-only "$new"
fi
git diff --cached --quiet || { echo "Staged changes present. No update." >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
GIT_INDEX_FILE="$tmp/index" git read-tree "$new"
if ! GIT_INDEX_FILE="$tmp/index" git diff --quiet "$new" --; then
    echo 'Local files differ. Keeping all files and the current branch unchanged.' >&2
    GIT_INDEX_FILE="$tmp/index" git diff --name-status "$new" -- >&2
    echo 'For an isolated checkout use git worktree add --detach ../VLM-RL-check FETCH_HEAD' >&2
    exit 1
fi
# Only the index and ref move. read-tree without -u never writes working files.
git read-tree "$new"
if ! git update-ref -m 'WU: reconnect matching files to fetched master' HEAD "$new" "$old"; then
    git read-tree "$old"
    exit 1
fi
git status --short --branch
