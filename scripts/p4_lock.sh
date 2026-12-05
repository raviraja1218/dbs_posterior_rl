#!/usr/bin/env bash
# Phase 4: forward checks -> read-only simulation data -> environment -> gate report -> checksums -> lock.
# Stops at the first failure (committed, kept on record). Re-running skips passed forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase4/logs
if [ -f "$LOGS/p4_fwd.log" ] && grep -qx "PHASE 4 FORWARD CHECKS PASS" "$LOGS/p4_fwd.log"; then echo "skip forward checks (passed)"
else
  echo "=================== forward checks (RL input format, value ranges, seal)"
  python -u -X faulthandler -W ignore scripts/p4_fwd_checks.py 2>&1 | tee /tmp/p4_fwd.log || true
  cp /tmp/p4_fwd.log $LOGS/p4_fwd.log
  if grep -qx "PHASE 4 FORWARD CHECKS PASS" /tmp/p4_fwd.log; then git add -A && git commit -qm "Phase 4 forward checks passed"
  else mv $LOGS/p4_fwd.log $LOGS/p4_fwd_FAIL.log; git add -A && git commit -qm "Phase 4 forward checks FAIL (kept on record)"; echo ">>> FORWARD CHECKS FAILED"; exit 1; fi
fi

echo "=================== lock 1/6: Phase 4 simulation data read-only, data checksums"
P4DATA="data/p4_ppc data/p4_ppc_floor data/p4_ppc_location data/p4_ppc_recal"
find $P4DATA -type f | sort | xargs sha256sum > results/phase4/data_checksums.sha256
chmod -R a-w $P4DATA

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase4/environment_phase4.yml
git add -A; git diff --cached --quiet || git commit -qm "Phase 4 lock: simulation data read-only, data checksums, environment export"

echo "=================== lock 3/6: gate report"
set +e
python -u -W ignore scripts/p4_gate_report.py | tee /tmp/p4_gate.log
GATE=${PIPESTATUS[0]}
set -e
cp /tmp/p4_gate.log $LOGS/p4_gate.log
if [ "$GATE" -ne 0 ]; then mv $LOGS/p4_gate.log $LOGS/p4_gate_FAIL.log; git add -A && git commit -qm "Phase 4 gate FAIL (kept on record)"; echo ">>> GATE FAILED"; exit 1; fi

echo "=================== lock 4/6: checksums"
{
  find results/phase4 -type f ! -name checksums.sha256
  ls scripts/p4_*.py scripts/p4_lock.sh
} | sort -u | xargs sha256sum > /tmp/p4_checksums.sha256
mv /tmp/p4_checksums.sha256 results/phase4/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(4):', pv.verify_locked(4), 'files OK')"
sha256sum -c --quiet results/phase4/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase4/data_checksums.sha256) simulation files OK"

echo "=================== lock 5/6: results read-only, commit, tag"
chmod -R a-w results/phase4
git add -A && git commit -qm "Phase 4 locked: gate report, checksums, read-only posteriors and results, environment export"
git tag -f phase4-locked
git log --oneline -1; git tag --contains HEAD | grep phase4-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
rm -rf /tmp/p4_*_jobs /tmp/p4_*_dev 2>/dev/null || true
df -h /mnt/c
echo "=================== PHASE 4 LOCKED"
