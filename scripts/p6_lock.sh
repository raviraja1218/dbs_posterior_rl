#!/usr/bin/env bash
# Phase 6: forward checks -> read-only data -> environment export -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase6/logs; mkdir -p $LOGS
if [ -f "$LOGS/p6_fwd.log" ] && grep -qx "PHASE 6 FORWARD CHECKS PASS" "$LOGS/p6_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (frozen policies on a test summary, frozen files, seal)"
  python -m pytest -q -p no:cacheprovider tests/test_td3.py tests/test_env.py 2>&1 | tail -1
  python -u -X faulthandler -W ignore scripts/p6_fwd_checks.py 2>&1 | grep --line-buffered -v -i "warn" | tee /tmp/p6_fwd.log || true
  cp /tmp/p6_fwd.log $LOGS/p6_fwd.log
  if grep -qx "PHASE 6 FORWARD CHECKS PASS" /tmp/p6_fwd.log; then git add -A && git commit -qm "Phase 6 forward checks passed"
  else mv $LOGS/p6_fwd.log $LOGS/p6_fwd_FAIL.log; git add -A && git commit -qm "Phase 6 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: Phase 6 data read-only, data checksums (replay buffers included; takes a few minutes)"
P6DATA=$(ls -d data/p6_* 2>/dev/null | tr '\n' ' ')
echo "data folders: $P6DATA"
find $P6DATA -type f | sort | xargs sha256sum > results/phase6/data_checksums.sha256
chmod -R a-w $P6DATA

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase6/environment_phase6.yml
git add -A; git diff --cached --quiet || git commit -qm "Phase 6 lock: data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
set +e
python -u -W ignore scripts/p6_gate_report.py | tee /tmp/p6_gate.log
GATE=${PIPESTATUS[0]}
set -e
cp /tmp/p6_gate.log $LOGS/p6_gate.log
if [ "$GATE" -ne 0 ]; then mv $LOGS/p6_gate.log $LOGS/p6_gate_FAIL.log; git add -A && git commit -qm "Phase 6 gate FAIL (kept on record)"; echo ">>> GATE FAILED"; exit 1; fi

echo "=================== lock 4/6: checksums"
{
  find results/phase6 -type f ! -name checksums.sha256
  ls configs/phase6_*.yaml src/dbsrl/rl/*.py scripts/p6_*.py scripts/p6_lock.sh
} | sort -u | xargs sha256sum > /tmp/p6_checksums.sha256
mv /tmp/p6_checksums.sha256 results/phase6/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(6):', pv.verify_locked(6), 'files OK')"
sha256sum -c --quiet results/phase6/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase6/data_checksums.sha256) data files OK"

echo "=================== lock 5/6: results, config and RL code read-only, commit, tag"
chmod -R a-w results/phase6 src/dbsrl/rl
chmod a-w configs/phase6_*.yaml
git add -A && git commit -qm "Phase 6 locked: gate report (deviations on record), checksums, read-only results/config/RL code"
git tag -f phase6-locked
git log --oneline -1; git tag --contains HEAD | grep phase6-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
rm -rf /tmp/p6_* 2>/dev/null || true
df -h /mnt/c
echo "=================== PHASE 6 LOCKED"
