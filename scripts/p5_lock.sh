#!/usr/bin/env bash
# Phase 5: forward checks -> read-only data -> environment export -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase5/logs
if [ -f "$LOGS/p5_fwd.log" ] && grep -qx "PHASE 5 FORWARD CHECKS PASS" "$LOGS/p5_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (tiny TD3, posterior / test-summary environment, seal)"
  python -m pytest -q -p no:cacheprovider tests/test_td3.py 2>&1 | tail -1
  python -u -X faulthandler -W ignore scripts/p5_fwd_checks.py 2>&1 | grep --line-buffered -v -i "warn" | tee /tmp/p5_fwd.log || true
  cp /tmp/p5_fwd.log $LOGS/p5_fwd.log
  if grep -qx "PHASE 5 FORWARD CHECKS PASS" /tmp/p5_fwd.log; then git add -A && git commit -qm "Phase 5 forward checks passed"
  else mv $LOGS/p5_fwd.log $LOGS/p5_fwd_FAIL.log; git add -A && git commit -qm "Phase 5 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: Phase 5 data read-only, data checksums"
P5DATA="data/p5_pavlides data/p5_baselines data/p5_sanity data/p5_sanity_r2 data/p5_diagnosis"
find $P5DATA -type f | sort | xargs sha256sum > results/phase5/data_checksums.sha256
chmod -R a-w $P5DATA

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase5/environment_phase5.yml
git add -A; git diff --cached --quiet || git commit -qm "Phase 5 lock: data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
set +e
python -u -W ignore scripts/p5_gate_report.py | tee /tmp/p5_gate.log
GATE=${PIPESTATUS[0]}
set -e
cp /tmp/p5_gate.log $LOGS/p5_gate.log
if [ "$GATE" -ne 0 ]; then mv $LOGS/p5_gate.log $LOGS/p5_gate_FAIL.log; git add -A && git commit -qm "Phase 5 gate FAIL (kept on record)"; echo ">>> GATE FAILED"; exit 1; fi

echo "=================== lock 4/6: checksums"
{
  find results/phase5 -type f ! -name checksums.sha256
  ls configs/phase5_*.yaml src/dbsrl/control/*.py src/dbsrl/rl/*.py scripts/p5_*.py scripts/p5_lock.sh tests/test_env.py tests/test_baselines.py tests/test_td3.py
} | sort -u | xargs sha256sum > /tmp/p5_checksums.sha256
mv /tmp/p5_checksums.sha256 results/phase5/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(5):', pv.verify_locked(5), 'files OK')"
sha256sum -c --quiet results/phase5/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase5/data_checksums.sha256) data files OK"

echo "=================== lock 5/6: results, configs and control code read-only, commit, tag"
chmod -R a-w results/phase5 src/dbsrl/control
chmod a-w configs/phase5_*.yaml
git add -A && git commit -qm "Phase 5 locked: gate report (5.4 deviation on record), checksums, read-only results/configs/control code"
git tag -f phase5-locked
git log --oneline -1; git tag --contains HEAD | grep phase5-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
rm -rf /tmp/p5_* 2>/dev/null || true
df -h /mnt/c
echo "=================== PHASE 5 LOCKED"
