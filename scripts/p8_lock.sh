#!/usr/bin/env bash
# Phase 8: forward checks -> read-only data -> environment export -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase8/logs; mkdir -p $LOGS
if [ -f "$LOGS/p8_fwd.log" ] && grep -qx "PHASE 8 FORWARD CHECKS PASS" "$LOGS/p8_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (every Results number in a CSV, seal)"
  true
  python -u -X faulthandler -W ignore scripts/p8_fwd_checks.py 2>&1 | grep --line-buffered -v -i "warn" | tee /tmp/p8_fwd.log || true
  cp /tmp/p8_fwd.log $LOGS/p8_fwd.log
  if grep -qx "PHASE 8 FORWARD CHECKS PASS" /tmp/p8_fwd.log; then git add -A && git commit -qm "Phase 8 forward checks passed"
  else mv $LOGS/p8_fwd.log $LOGS/p8_fwd_FAIL.log; git add -A && git commit -qm "Phase 8 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: Phase 8 data read-only, data checksums (fits, raw episodes and runs; takes a few minutes)"
P8DATA=$(ls -d data/p8_* 2>/dev/null | tr '\n' ' ')
echo "data folders: $P8DATA"
find $P8DATA -type f | sort | xargs sha256sum > results/phase8/data_checksums.sha256
chmod -R a-w $P8DATA

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase8/environment_phase8.yml
git add -A; git diff --cached --quiet || git commit -qm "Phase 8 lock: data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
set +e
python -u -W ignore scripts/p8_gate_report.py | tee /tmp/p8_gate.log
GATE=${PIPESTATUS[0]}
set -e
cp /tmp/p8_gate.log $LOGS/p8_gate.log
if [ "$GATE" -ne 0 ]; then mv $LOGS/p8_gate.log $LOGS/p8_gate_FAIL.log; git add -A && git commit -qm "Phase 8 gate FAIL (kept on record)"; echo ">>> GATE FAILED"; exit 1; fi

echo "=================== lock 4/6: checksums"
{
  find results/phase8 -type f ! -name checksums.sha256
  ls scripts/p8_*.py scripts/p8_lock.sh
} | sort -u | xargs sha256sum > /tmp/p8_checksums.sha256
mv /tmp/p8_checksums.sha256 results/phase8/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(8):', pv.verify_locked(8), 'files OK')"
sha256sum -c --quiet results/phase8/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase8/data_checksums.sha256) data files OK"

echo "=================== lock 5/6: results read-only, commit, tag"
chmod -R a-w results/phase8
true
git add -A && git commit -qm "Phase 8 locked: gate report (deviations on record), checksums, read-only results"
git tag -f phase8-locked
git log --oneline -1; git tag --contains HEAD | grep phase8-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
rm -rf /tmp/p8_* 2>/dev/null || true
df -h /mnt/c
echo "=================== PHASE 8 LOCKED"
