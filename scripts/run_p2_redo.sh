#!/usr/bin/env bash
# Phase 2 redo with prior v2 (CHANGE_LOG, step 2.4 stage-1 FAIL -> back to 2.1 per Execution Plan).
# Runs 2.1b -> 2.1 -> 2.2 -> 2.3 -> 2.4 stages 1-3. Commits every step; stops at the first FAIL and commits
# that log too (failures stay on record). Re-running skips passed steps and resumes an unfinished bank stage.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
LOGS=results/phase2/logs
step() {   # step NAME COMMIT_MESSAGE script args...
  local name=$1 msg=$2; shift 2
  if [ -f "$LOGS/$name.log" ] && grep -qE "(PASS|REVISION DONE)$" "$LOGS/$name.log"; then echo "skip $name (passed)"; return; fi
  echo "=================== $name"
  python -u -X faulthandler -W ignore "$@" 2>&1 | grep -v -i -E "fooof|specparam|^\s*$" | tee /tmp/$name.log || true
  mkdir -p "$LOGS"; cp /tmp/$name.log "$LOGS/$name.log"
  if grep -qE "^(STEP [0-9.]+( STAGE [0-9])? PASS|PRIOR REVISION DONE)$" /tmp/$name.log; then
    git add -A && git commit -qm "$msg"
  else
    mv "$LOGS/$name.log" "$LOGS/${name}_FAIL.log"; git add -A && git commit -qm "$name FAIL (kept on record)"
    echo ">>> $name FAILED - stopping. Log: $LOGS/${name}_FAIL.log"; exit 1
  fi
}
if [ ! -d data/superseded_prior_v1 ]; then      # archive prior-v1 Phase 2 data and results
  mkdir -p data/superseded_prior_v1
  mv data/p2_pilot_100 data/p2_cohort data/p2_sim_bank data/superseded_prior_v1/
  git mv results/phase2 results/superseded_prior_v1_phase2
  git commit -qm "Archive prior-v1 Phase 2 data/results (superseded; v1 sealed test truths never opened)"
fi
step p2_1b "Step 2.1b: prior v2 (trimmed where v1 gave non-physiological rates)" \
     scripts/p2_1b_prior_revision.py data/superseded_prior_v1/p2_sim_bank/bank_v1.zarr
step p2_1 "Step 2.1 (prior v2): checks and Table 1" scripts/p2_1_prior.py
step p2_2 "Step 2.2 (prior v2): pilot" scripts/p2_2_pilot.py
step p2_3 "Step 2.3 (prior v2): cohort generated, test set sealed" scripts/p2_3_cohort.py
for S in 1 2 3; do
  step p2_4_stage$S "Step 2.4 (prior v2): bank stage $S passed" scripts/p2_4_bank.py --stage $S
done
echo "=================== PHASE 2 REDO: steps 2.1-2.4 PASSED"
cat results/phase2/metrics/bank_validity_by_stage.csv; du -sh data/p2_sim_bank/
