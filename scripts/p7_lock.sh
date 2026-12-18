#!/usr/bin/env bash
# Phase 7: forward checks -> read-only data -> environment export -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase7/logs; mkdir -p $LOGS
if [ -f "$LOGS/p7_fwd.log" ] && grep -qx "PHASE 7 FORWARD CHECKS PASS" "$LOGS/p7_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (every Results number in a CSV, seal)"
  true
  python -u -X faulthandler -W ignore scripts/p7_fwd_checks.py 2>&1 | grep --line-buffered -v -i "warn" | tee /tmp/p7_fwd.log || true
  cp /tmp/p7_fwd.log $LOGS/p7_fwd.log
  if grep -qx "PHASE 7 FORWARD CHECKS PASS" /tmp/p7_fwd.log; then git add -A && git commit -qm "Phase 7 forward checks passed"
  else mv $LOGS/p7_fwd.log $LOGS/p7_fwd_FAIL.log; git add -A && git commit -qm "Phase 7 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: Phase 7 data read-only, data checksums (fits, raw episodes and runs; takes a few minutes)"
P7DATA=$(ls -d data/p7_* 2>/dev/null | tr '\n' ' ')
echo "data folders: $P7DATA"
find $P7DATA -type f | sort | xargs sha256sum > results/phase7/data_checksums.sha256
chmod -R a-w $P7DATA

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase7/environment_phase7.yml
git add -A; git diff --cached --quiet || git commit -qm "Phase 7 lock: data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
set +e
python -u -W ignore scripts/p7_gate_report.py | tee /tmp/p7_gate.log
GATE=${PIPESTATUS[0]}
set -e
cp /tmp/p7_gate.log $LOGS/p7_gate.log
if [ "$GATE" -ne 0 ]; then mv $LOGS/p7_gate.log $LOGS/p7_gate_FAIL.log; git add -A && git commit -qm "Phase 7 gate FAIL (kept on record)"; echo ">>> GATE FAILED"; exit 1; fi

echo "=================== lock 4/6: checksums"
{
  find results/phase7 -type f ! -name checksums.sha256
  ls scripts/p7_*.py scripts/p7_lock.sh
} | sort -u | xargs sha256sum > /tmp/p7_checksums.sha256
mv /tmp/p7_checksums.sha256 results/phase7/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(7):', pv.verify_locked(7), 'files OK')"
sha256sum -c --quiet results/phase7/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase7/data_checksums.sha256) data files OK"

echo "=================== lock 5/6: results read-only, commit, tag"
chmod -R a-w results/phase7
true
git add -A && git commit -qm "Phase 7 locked: gate report (deviations on record), checksums, read-only results"
git tag -f phase7-locked
git log --oneline -1; git tag --contains HEAD | grep phase7-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
rm -rf /tmp/p7_* 2>/dev/null || true
df -h /mnt/c
echo "=================== PHASE 7 LOCKED"
