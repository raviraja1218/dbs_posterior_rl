#!/usr/bin/env bash
# Phase 2: step 2.5 audit -> forward checks -> read-only data -> gate report -> checksums -> lock (six actions).
# Stops at the first failure (committed, kept on record). Re-running skips the passed audit / forward checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase2/logs
run() {   # run NAME PASS_LINE COMMIT_MSG script
  local name=$1 passline=$2 msg=$3; shift 3
  if [ -f "$LOGS/$name.log" ] && grep -qx "$passline" "$LOGS/$name.log"; then echo "skip $name (passed)"; return; fi
  echo "=================== $name"
  python -u -X faulthandler -W ignore "$@" 2>&1 | grep -v -i -E "fooof|specparam|deprecat|^\s*$" | tee /tmp/$name.log || true
  cp /tmp/$name.log "$LOGS/$name.log"
  if grep -qx "$passline" /tmp/$name.log; then git add -A && git commit -qm "$msg"
  else mv "$LOGS/$name.log" "$LOGS/${name}_FAIL.log"; git add -A && git commit -qm "$name FAIL (kept on record)"
       echo ">>> $name FAILED - stopping"; exit 1; fi
}
run p2_5_audit "STEP 2.5 PASS" "Step 2.5: data audit passed" scripts/p2_5_audit.py
run p2_fwd "PHASE 2 FORWARD CHECKS PASS" "Phase 2 forward checks passed" scripts/p2_fwd_checks.py

echo "=================== lock 1/6: dataset folders read-only"
chmod -R a-w data/p2_pilot_100 data/p2_cohort data/p2_sim_bank data/superseded_prior_v1

echo "=================== lock 2/6: environment export"
"${CONDA_EXE:-conda}" env export -n dbsrl --no-builds | grep -v "^prefix:" > results/phase2/environment_phase2.yml
if ! grep -q "environment.yml" results/phase0/checksums.sha256 results/phase1/checksums.sha256; then
  cp results/phase2/environment_phase2.yml environment.yml
fi
git add -A; git diff --cached --quiet || git commit -qm "Phase 2 lock: data read-only, environment export"

echo "=================== lock 3/6: gate report"
python -u -W ignore scripts/p2_gate_report.py | tee /tmp/p2_gate.log
cp /tmp/p2_gate.log $LOGS/p2_gate.log

echo "=================== lock 4/6: checksums"
{
  find results/phase2 results/superseded_prior_v1_phase2 -type f ! -name checksums.sha256
  ls configs/phase2_prior.yaml configs/phase2_prior_v1.yaml src/dbsrl/cohort/prior.py scripts/p2_*.py \
     scripts/sim_worker.py scripts/run_p2_redo.sh scripts/p2_lock.sh
  find data/p2_pilot_100 data/p2_cohort -type f
  find data/p2_sim_bank -type f -name ".z*"
} | sort | xargs sha256sum > /tmp/p2_checksums.sha256
mv /tmp/p2_checksums.sha256 results/phase2/checksums.sha256
python -c "import sys; sys.path.insert(0,'src'); from dbsrl import provenance as pv; print('verify_locked(2):', pv.verify_locked(2), 'files OK')"
sha256sum -c --quiet results/phase2/data_checksums.sha256 && echo "data_checksums.sha256: all $(wc -l < results/phase2/data_checksums.sha256) bank/cohort/pilot files OK"

echo "=================== lock 5/6: results read-only, commit, tag"
chmod -R a-w results/phase2 results/superseded_prior_v1_phase2 configs/phase2_prior.yaml configs/phase2_prior_v1.yaml
git add -A && git commit -qm "Phase 2 locked: gate report, checksums, read-only data and results, environment export"
git tag -f phase2-locked
git log --oneline -1; git tag --contains HEAD | grep phase2-locked

echo "=================== lock 6/6: clean caches, disk"
pip cache purge || true
"${CONDA_EXE:-conda}" clean -a -y > /dev/null && echo "conda caches cleaned"
df -h /mnt/c
echo "=================== PHASE 2 LOCKED"
