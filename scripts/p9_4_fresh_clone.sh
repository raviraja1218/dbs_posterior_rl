#!/usr/bin/env bash
# Step 9.4 fresh-clone test: download the repository from GitHub into a new folder, link the simulation data, rebuild
# every figure and table with one command and compare with the committed versions. Writes
# results/phase9/logs/fresh_clone_check.txt in this (local) repository; the clone is deleted afterwards.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
URL=$(git -C "$REPO" remote get-url origin)
LOCAL=$(git -C "$REPO" rev-parse HEAD); REMOTE=$(git ls-remote "$URL" refs/heads/main | cut -f1)
[ "$LOCAL" = "$REMOTE" ] || { echo "push first: local $LOCAL, GitHub $REMOTE"; exit 1; }
DATA=$(readlink -f "$REPO/data")
D=$(mktemp -d /tmp/dbs_fresh_XXXX)
echo "cloning $URL into $D ..."
git clone --quiet "$URL" "$D/dbs_posterior_rl"
cd "$D/dbs_posterior_rl"
ln -s "$DATA" data
set +e
python scripts/p9_reproduce.py
rc=$?
set -e
{ echo "fresh clone of $URL at $(git rev-parse HEAD) on $(date -u +%FT%TZ)"; echo "clone folder: $D (deleted after the test)"
  echo "data: symlink to the local simulation data (not in the repository)"; cat results/phase9/logs/reproduce_check.txt; } \
  > "$REPO/results/phase9/logs/fresh_clone_check.txt"
cd /; rm -rf "$D"
cat "$REPO/results/phase9/logs/fresh_clone_check.txt"
[ $rc -eq 0 ] && echo "STEP 9.4 FRESH-CLONE PASS" || { echo "STEP 9.4 FRESH-CLONE FAIL"; exit 1; }
