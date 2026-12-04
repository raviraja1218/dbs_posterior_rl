"""Phase 3 gate: collects every step's result, checks the frozen estimator and the seal, writes GATE_REPORT.md.
Plan gate: "features fixed; one estimator chosen and frozen; calibration passed" (+ forward checks)."""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase3/metrics"
J = lambda f: json.loads((M / f).read_text())
s1, fc, pil, pfix, full, cal, cfix, fwd = (J("step3_1.json"), J("features_check.json"), J("npe_pilot.json"),
                                          J("npe_pilot_fix.json"), J("npe_full.json"), J("calibration.json"),
                                          J("calibration_fix.json"), J("forward_checks.json"))
t = fc["targets"]; v3 = cfix.get("part3_ensemble_prereg", {}); v0 = cfix["part0_single_model_prereg"]
final_ok = (R / "results/phase3/models/npe_final.pt").exists()
rows = [
 ("3.1 unit tests pass; features recover known peak frequency and exponent", s1["unit_tests_passed"], s1["unit_test_summary"]),
 ("3.2 T1 0 missing values (bank and cohort)", t["T1_no_missing"]["PASS"],
  f"bank {t['T1_no_missing']['missing_bank']}, cohort {t['T1_no_missing']['missing_cohort']}"),
 ("3.2 T2 FOOOF R2 >= 0.90 for >= 95% of items", t["T2_fooof_r2"]["PASS"],
  f"{t['T2_fooof_r2']['share_bank_at_or_above']:.3f} (median {t['T2_fooof_r2']['r2_median_bank']:.3f}); DEVIATION: descriptive"),
 ("3.2 T3 every feature |Spearman| >= 0.10 with a parameter", t["T3_feature_varies"]["PASS"],
  ", ".join(f"{k} {v:.2f}" for k, v in t["T3_feature_varies"]["max_abs_rho"].items())),
 ("3.3 pilot NPE: converges; loop gains correlate with truth", pil["PASS"],
  f"g_stn_gpe rho {pil['spearman_posterior_mean_vs_truth']['g_stn_gpe']['rho']:.3f}; ensemble also "
  f"{'passed' if pfix.get('PASS') else 'failed'}; DEVIATION: carried to H1"),
 ("3.4 full NPE converged; chosen on held-out log-probability", full["PASS"],
  f"{full['chosen']}: {full['reason']}"),
 ("3.5 calibration, single model (PREREGISTERED criteria)", v0["PASS"],
  f"joint coverage 50% {v0['joint50']:.3f} / 90% {v0['joint90']:.3f}"),
 ("3.5 calibration, ensemble of 5 (PREREGISTERED criteria; plan remedy)", v3.get("PASS", False),
  f"SBC bins out max {max(v3['sbc_bins_outside_band'].values()) if v3 else '-'}; joint 50% {v3.get('joint50', 0):.3f} / "
  f"90% {v3.get('joint90', 0):.3f}; marginal min 50% {min(v3['coverage50'].values()) if v3 else 0:.3f} / "
  f"90% {min(v3['coverage90'].values()) if v3 else 0:.3f}"),
 ("Forward F1: frozen estimator on 10 dev patients, samples inside prior", fwd["F1_dev_patients"]["PASS"], fwd["F1_dev_patients"]["estimator"]),
 ("Forward F2: band-power-only estimator runs on 10 dev patients", fwd["F2_band_power_variant"]["PASS"],
  f"held-out mean log q {fwd['F2_band_power_variant']['heldout_mean_log_q']:.3f}"),
 ("Forward F3: test patient posterior from recording only; seal unchanged", fwd["F3_test_patient_seal"]["PASS"],
  f"seal unchanged {fwd['F3_test_patient_seal']['seal_unchanged']}"),
]
gate = {"features fixed (3.1 tests, 3.2 T1 and T3)": s1["unit_tests_passed"] and t["T1_no_missing"]["PASS"] and t["T3_feature_varies"]["PASS"],
        "one estimator chosen and frozen (3.4; npe_final.pt)": full["PASS"] and final_ok,
        "calibration passed (3.5, preregistered criteria)": bool(v3.get("PASS", False)),
        "forward checks": fwd["PASS"]}
PASS = all(gate.values())
L = ["# Phase 3 gate report: features and neural posterior estimator", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.",
     "", "| Target | Result | Measured |", "|---|---|---|"]
L += [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in rows]
L += ["", "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"]
L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS' if PASS else 'FAIL'}**", "", "## Failures and deviations on record (results/CHANGE_LOG.md)", "",
      "1. Step 3.2 T2 FAILED (FOOOF R2 >= 0.90 for 95% of 4 s windows; 8.7% reached it). A pre-declared fix rule found no "
      "allowed fix: a lower-variance estimator broke the 3.1 accuracy tolerances, and no window length up to 30 s reached "
      "the target. Cause: spectral-estimation variance of short recordings. Deviation (author's standing instruction): T2 "
      "made descriptive; pipeline unchanged; calibration (3.5) is the operative check.",
      "2. Step 3.3 FAILED (pilot: g_stn_gpe posterior-mean rho 0.066, one-sided p 0.0018 > 0.001); data checks clean; an "
      "ensemble of 5 gave the same answer. 'Fewer parameters' not applied (it cannot change the g_stn_gpe marginal "
      "without re-simulating). Deviation: all 10 parameters kept; weak g_stn_gpe identifiability carried to H1. The full "
      f"model B raises its rho to {full['models']['B_cnn']['rho']['g_stn_gpe']:.2f}.",
      "3. Step 3.5 first run used non-preregistered criteria; re-judged under the PREREGISTRATION row, the single model "
      "failed on joint 50% coverage (0.436 < 0.45). Plan remedy in order: data checks (clean), then an ensemble of 5 "
      "model-B NPEs, which passes. npe_final.pt = the ensemble (single model kept as npe_final_single.pt).",
      f"4. Model choice (3.4): {full['chosen']}, {full['reason']}.",
      "", "## Frozen outputs", "", "- Feature pipeline: `src/dbsrl/features/` (unit tests `tests/test_features.py`).",
      "- Estimator: `results/phase3/models/npe_final.pt` (EnsemblePosterior of 5 NSF + 1D-CNN NPEs; input: 100-bin log "
      "spectrum, median over 4 s windows for 60 s recordings; output: prior-v2 unit cube).",
      "- Band-power-only estimator (Phase 7 ablation): `results/phase3/models/npe_bp.pt`.",
      "- The 150 test truths remain sealed; opened next in step 7.1."]
(R / "results/phase3/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in rows:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else 'FAIL'}  {k}")
print("PHASE 3 GATE PASS" if PASS else "PHASE 3 GATE FAIL")
sys.exit(0 if PASS else 1)
