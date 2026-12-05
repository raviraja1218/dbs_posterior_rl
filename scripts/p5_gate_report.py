"""Phase 5 gate: collects every step's result and writes results/phase5/GATE_REPORT.md (frozen at the lock).
Plan gate: "environment tested on both models; baselines reproduce known behaviour; reward frozen" (+ forward checks).
Decision on record (CHANGE_LOG, author's standing instruction): step 5.4 FAILED twice under the PREREGISTRATION row and
is reported as a model finding; the gate item "baselines reproduce known behaviour" is recorded as PARTLY reproduced,
and Phase 5 is locked with that deviation, as for the Phase 3 T2 deviation."""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase5/metrics"
J = lambda f: json.loads((M / f).read_text())
e1, e2, sp, pc, pr, tu = J("env_meanfield.json"), J("env_spiking.json"), J("env_speed.json"), J("pavlides_calibration.json"), \
    J("pavlides_calibration_refined.json"), J("baseline_tuning.json")
s1, s2, dg, rw, fw = J("baseline_sanity_prereg.json"), J("baseline_sanity_r2.json"), J("baseline_diagnosis.json"), J("reward_check.json"), \
    J("forward_checks.json")
ch = tu["chosen"]
rows = [
 ("5.1 mean-field environment: same seed identical; no crash in 1,000 random episodes", e1["PASS"],
  f"{e1['episodes']} episodes, {e1['crashes']} crashes, {e1['failed']} failed; continuous/none Pb {e1['T4_median_pb_ratio']:.3f}"),
 ("5.1b Pavlides DBS gain calibrated on dev patients (first run)", pc["PASS"],
  f"C1 fits complete {pc['C1_fits_complete']}, C3 within 5 points {pc['C3_within_0.05']} (coarse gain {pc['dbs_gain']:.3f})"),
 ("5.1b remedy (fit failures listed, refined gain search)", pr["PASS"],
  f"gain {pr['dbs_gain']:.4f}; difference {pr['difference'] * 100:.1f} points; {len(pr['fit_failures'])} fit failures; "
  f"{pr['calibration_patients']} patients"),
 ("5.2 spiking environment: same tests; >= 20 env-steps/s", e2["PASS"] and sp["PASS"],
  f"best {sp['best']:.0f} steps/s; {e2['crashes']} process crashes"),
 ("5.3 four classical controllers on all 50 dev patients; tuning written down", tu["PASS"],
  f"{tu['n_settings']} settings (3 rounds); continuous A {ch['continuous']['A']}; single p_hi {ch['single']['p_hi']}, "
  f"A {ch['single']['A']}; dual ({ch['dual']['p_lo']},{ch['dual']['p_hi']}); PI p_hi {ch['pi']['p_hi']}"),
 ("5.4 round 1, PREREGISTRATION row (re-judged)", s1["PASS"],
  "; ".join(f"{k} {v['points_below_continuous']:.1f} points below, less energy {v['less_energy']}" for k, v in s1["C2"].items())),
 ("5.4 round 2 (thresholds extended), PREREGISTRATION row", s2["PASS"],
  "; ".join(f"{k} {v['points_below_continuous']:.1f} points below, less energy {v['less_energy']}" for k, v in s2["B2"].items())),
 ("5.4 diagnosis [descriptive]", True,
  f"clean vs device reduction {dg['continuous_reduction_clean_median'] * 100:.1f}% / {dg['continuous_reduction_device_median'] * 100:.1f}%; "
  f"noise floor {dg['device_noise_floor_fraction_median']:.2f}; recovery after switch-off {dg['steps_to_63pct_after_switch_off']} steps"),
 ("5.5 reward weights not degenerate; reward frozen", rw["PASS"],
  "; ".join(f"lambda {k}: best {v['best_controller']} {v['best_params']}" for k, v in rw["by_lambda"].items())),
 ("Forward F1: tiny TD3 beats random actions (mean-field, 10,000 steps)", fw["F1"]["PASS"],
  f"agent {fw['F1']['agent_mean']:.1f} vs random {fw['F1']['random_mean']:.1f} (p {fw['F1']['p']:.2g})"),
 ("Forward F2: environment from posterior samples and from a test summary", fw["F2"]["PASS"], f"{fw['F2'].get('a')}; {fw['F2'].get('b')}"),
 ("Forward F3: seal unchanged", fw["F3"]["PASS"], f"{fw['F3']['files']} files"),
]
c2 = s2["B2"]
gate = {"environment tested on both models (5.1, 5.2)": e1["PASS"] and e2["PASS"] and sp["PASS"],
        "baselines reproduce known behaviour (5.4)": False,
        "reward frozen (5.5)": rw["PASS"] and (R / "configs/phase5_reward.yaml").exists(),
        "forward checks": fw["PASS"]}
lockable = gate["environment tested on both models (5.1, 5.2)"] and gate["reward frozen (5.5)"] and gate["forward checks"] \
    and tu["PASS"] and pr["PASS"]
L = ["# Phase 5 gate report: control environment and classical baselines", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.",
     "", "| Target | Result | Measured |", "|---|---|---|"]
L += [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in rows]
L += ["", "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"]
L += [f"| {k} | {'PASS' if v else 'PARTLY (FAIL on record; see deviation 3)' if '5.4' in k else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS WITH RECORDED DEVIATION (5.4)' if lockable else 'FAIL'}**", "",
      "## Failures and deviations on record (results/CHANGE_LOG.md)", "",
      "1. 5.1b: first run FAILED (2 fit failures, targets without a beta peak; coarse grid 5.7 points off). Remedy: fit "
      f"failures listed and excluded; refined search -> gain {pr['dbs_gain']:.4f} ({pr['difference'] * 100:.1f} points).",
      "2. 5.3: the first in-process attempt segfaulted (jaxlib/WSL); fixed with one batch per subprocess. The tuning grid was "
      "extended twice because optima sat at grid edges (continuous amplitude; adaptive thresholds). Both extensions were "
      "decided after seeing results and can only strengthen the baselines (conservative for H2).",
      "3. 5.4 FAILED twice under the PREREGISTRATION row (aDBS uses less energy but suppresses beta ~20 points less than "
      f"continuous DBS: single {c2['single']['points_below_continuous']:.1f}, dual {c2['dual']['points_below_continuous']:.1f}). "
      "The first 5.4 script used its own 'comparable' rule; it was re-judged under the row (same verdict). Cause: the "
      "controllers are tuned to the energy-priced reward, and in this model beta recovers within ~300 ms of stimulation "
      "stopping while bursts > 400 ms are rare, so intermittent stimulation loses suppression roughly in proportion to time "
      "off. Reported as a model finding; the reward was not changed; Phase 5 locked with this deviation (author's instruction).",
      "4. Step 4.4 statistic: PREREGISTRATION H1 uses the mean shrinkage over patients (> 0.5); 4.4 used the median. "
      "Recomputed on the locked posteriors (results/corrections/h1_prereg_statistic.json): same 3/10 identifiable.",
      "", "## Frozen outputs", "",
      "- `configs/phase5_reward.yaml` (reward, weights, normalization, timing, observation), `configs/phase5_baselines.yaml`, "
      "`configs/phase5_pavlides_dbs.yaml`.",
      "- `src/dbsrl/control/` (environments, device stream, observation, reward, baselines); `src/dbsrl/rl/td3.py` (checksummed).",
      "- Tables: `baseline_tuning.csv` (Table S3), `baseline_dev_scores.csv`, `baseline_dev_scores_r2.csv`; Fig 4 traces "
      "`baseline_traces_r2.pdf` (round-1 version kept)."]
(R / "results/phase5/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in rows:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else ('PARTLY' if '5.4' in k else 'FAIL')}  {k}")
print("PHASE 5 GATE PASS WITH RECORDED DEVIATION (5.4)" if lockable else "PHASE 5 GATE FAIL")
sys.exit(0 if lockable else 1)
