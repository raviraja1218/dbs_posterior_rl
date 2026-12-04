#!/usr/bin/env bash
# Phase 3: forward checks -> read-only feature data -> environment -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase3/logs
FILTER="triangular|solve_triangular|outputs, _|X = torch|should be replaced|specparam|deprecat|fully functional|from fooof import|^\s*$"
if [ -f "$LOGS/p3_fwd.log" ] && grep -qx "PHASE 3 FORWARD CHECKS PASS" "$LOGS/p3_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (trains the band-power-only NPE, ~1 h)"
  python -u -X faulthandler -W ignore scripts/p3_fwd_checks.py 2>&1 | grep -v -i -E "$FILTER" | tee /tmp/p3_fwd.log || true
  cp /tmp/p3_fwd.log $LOGS/p3_fwd.log
  if grep -qx "PHASE 3 FORWARD CHECKS PASS" /tmp/p3_fwd.log; then git add -A && git commit -qm "Phase 3 forward checks passed"
  else mv $LOGS/p3_fwd.log $LOGS/p3_fwd_FAIL.log; git add -A && git commit -qm "Phase 3 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: feature data read-only, data checksums"
find data/p3_features -type f | sort | xargs sha256sum > results/phase3/data_checksums.sha256
chmod -R a-w data/p3_features

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase3/environment_phase3.yml
if ! grep -q "environment.yml" results/phase0/checksums.sha256 results/phase1/checksums.sha256 results/phase2/checksums.sha256; then
  cp results/phase3/environment_phase3.yml environment.yml
fi
git add -A; git diff --cached --quiet || git commit -qm "Phase 3 lock: feature data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
python -u -W ignore scripts/p3_gate_report.py | tee /tmp/p3_gate.log
cp /tmp/p3_gate.log $LOGS/p3_gate.log

echo "=================== lock 4/6: checksums"
{
  find results/phase3 -type f ! -name checksums.sha256
  ls configs/phase3_features.yaml src/dbsrl/features/*.py src/dbsrl/inference/*.py tests/test_features.py \
     scripts/p3_*.py scripts/p3_lock.sh
  find data/p3_features -type f -name "*.np*" -o -type f -name "*.json" -path "data/p3_features/*" -o -type f -name ".z*" -path "data/p3_features/*"
} | sort -u | xargs sha256sum > /tmp/p3_checksums.sha256
mv /tmp/p3_checksums.sha256 results/phase3/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(3):', pv.verify_locked(3), 'files OK')"
sha256sum -c --quiet results/phase3/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase3/data_checksums.sha256) feature files OK"

echo "=================== lock 5/6: results read-only, commit, tag"
chmod -R a-w results/phase3 configs/phase3_features.yaml
git add -A && git commit -qm "Phase 3 locked: gate report, checksums, read-only features and results, environment export"
git tag -f phase3-locked
git log --oneline -1; git tag --contains HEAD | grep phase3-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
df -h /mnt/c
echo "=================== PHASE 3 LOCKED"
