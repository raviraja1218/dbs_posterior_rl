#!/usr/bin/env bash
# Step 9.2: code, results and figures to GitHub (definitions: CHANGE_LOG 2026-12-20 step 9.2).
# Adds LICENSE / .gitignore / short README if missing, commits, runs the pre-push check (stops on FAIL), pushes main and
# all tags, then verifies the remote hash and tags and records them in results/phase9/logs/github_push.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/raviraja1218/dbs_posterior_rl.git
L=results/phase9/logs; mkdir -p $L

for pat in "data" "data/" "__pycache__/" "*.pyc" "*.part" ".ipynb_checkpoints/" ".env" "*.egg-info/"; do
  grep -qxF "$pat" .gitignore 2>/dev/null || echo "$pat" >> .gitignore
done
[ -f LICENSE ] || cat > LICENSE <<'LIC'
MIT License

Copyright (c) 2026 the dbs_posterior_rl authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
LIC
[ -f README.md ] || cat > README.md <<'RD'
# dbs_posterior_rl

Posterior-conditioned closed-loop deep brain stimulation for Parkinson's disease, **entirely in silico**.

A spiking basal-ganglia network (JAX) generates 200 virtual patients; simulation-based inference (neural posterior
estimation) estimates each patient's hidden network settings from a 60 s device recording; reinforcement-learning
controllers use those estimates to set the stimulation amplitude. Results are compared with continuous DBS and adaptive
(threshold, PI) DBS, with pre-registered hypotheses, and checked on real resting STN-LFP (OpenNeuro ds004998).

**Status:** manuscript in preparation. All phases 0-8 are locked (tags `phase0-locked` ... `phase8-locked`); every
result file is checksummed (`results/phaseN/checksums.sha256`). This is a computational study with no clinical claims.

**Install:** a conda environment `dbsrl` (Python 3.10); the exported environment file and the one-command
reproduction script follow in step 9.4. Simulation data (`data/`) are not in the repository; OpenNeuro ds004998 must be
obtained from OpenNeuro.

Code: MIT licence. Results and figures: CC BY 4.0.
RD
git add .gitignore LICENSE README.md paper results/phase9 scripts/p9_2_repo_check.py scripts/p9_2_push.sh
git diff --cached --quiet || git commit -qm "Phase 9.2: licence, .gitignore, README, figures; pre-push check"

echo "=================== pre-push check"
python scripts/p9_2_repo_check.py
git add results/phase9/logs/repo_check.txt; git diff --cached --quiet || git commit -qm "Phase 9.2: pre-push check passed"

echo "=================== push (sign-in prompt: GitHub username, then a personal access token as the password)"
git remote get-url origin >/dev/null 2>&1 || git remote add origin "$URL"
[ "$(git remote get-url origin)" = "$URL" ] || { echo "origin is $(git remote get-url origin), expected $URL"; exit 1; }
git branch -M main
git config http.postBuffer 524288000
git push -u origin main --tags

echo "=================== verify remote"
LOCAL=$(git rev-parse HEAD); REMOTE=$(git ls-remote origin refs/heads/main | cut -f1)
NT=$(git ls-remote --tags origin | grep -c "refs/tags/phase[0-8]-locked$" || true)
{ echo "remote: $URL"; echo "date_utc: $(date -u +%FT%TZ)"; echo "local_head: $LOCAL"; echo "remote_main: $REMOTE"
  echo "lock_tags_on_remote: $NT/9"; } > $L/github_push.txt
cat $L/github_push.txt
[ "$LOCAL" = "$REMOTE" ] && [ "$NT" -eq 9 ] || { echo "STEP 9.2 FAIL"; exit 1; }
git add $L/github_push.txt && git commit -qm "Phase 9.2: GitHub push verified" && git push -q origin main
echo "STEP 9.2 PASS (main and 9 lock tags on GitHub; pre-push check clean)"
