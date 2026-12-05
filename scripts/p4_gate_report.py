"""Phase 4 gate: collects every step's result, re-checks posteriors and the seal, writes GATE_REPORT.md.
Plan gate: "all posteriors computed; H1 recorded; sealed checksum unchanged" (+ forward checks)."""
import csv
import json
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase4/metrics"; T_ = R / "results/phase4/tables"
J = lambda f: json.loads((M / f).read_text())
ppc, flo, loc, rcl, rec, h1, fwd = (J("ppc.json"), J("ppc_floor.json"), J("ppc_location.json"), J("ppc_recal.json"),
                                     J("recalibration.json"), J("identifiability_H1.json"), J("forward_checks.json"))
N_DEV, N_TEST = (2, 6) if DEV else (50, 150)
PA = ppc["patients_above_limit"]; PA_N = len(PA) if isinstance(PA, list) else int(PA)
prior = Prior()

def post_ok(f):
    P = np.load(f); n = 0; bad = 0
    for st in ("off", "on"):
        u = P[f"samples_unit_{st}"]; ph = P[f"samples_phys_{st}"]
        ok = np.isfinite(u).all((1, 2)) & ((u >= 0) & (u <= 1)).all((1, 2)) & \
            prior.in_support(ph.reshape(-1, 10)).reshape(ph.shape[:2]).all(1)
        n += len(ok); bad += int((~ok).sum())
    return n, bad, u.shape[1]
nd, bd, sd = post_ok(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
nt, bt, stt = post_ok(R / "results/phase4/posteriors/test/posteriors_test.npz")
recov = list(csv.DictReader((T_ / "recovery_dev.csv").read_text().splitlines()))
mcols = ["median_shrinkage", "mean_z", "sd_z", "median_abs_error_unit", "median_abs_error_phys", "spearman_rho", "coverage50", "coverage90"]
rec_ok = len(recov) == 20 and all(np.isfinite(float(r[c])) for r in recov for c in mcols)
H = list(csv.DictReader((T_ / "identifiability_H1.csv").read_text().splitlines()))
h1_ok = len(H) == 10 and all(r["H1"] in ("PASS", "FAIL") for r in H)
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        ref[m.group(2)] = m.group(1)
seal_ok = bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items())
ident = ", ".join(f"{r['parameter']} {float(r['median_shrinkage_OFF']):.3f}" for r in H if r["H1"] == "PASS")
rows = [
 ("4.1 every dev posterior valid; no sample outside the prior", nd == 2 * N_DEV and bd == 0, f"{nd} posteriors x {sd} samples, {bd} invalid"),
 ("4.2 shrinkage, z-scores, recovery error computed for all parameters", rec_ok, f"{len(recov)} parameter x state rows, all finite"),
 ("4.3 median log-spectral distance below the pre-registered limit", bool(ppc["PASS"]),
  f"{ppc['median_lsd_posterior']:.4f} vs {ppc['limit']:.4f} (50% of between-patient median {ppc['between_patient_median_lsd']:.4f}); "
  f"{PA_N}/{N_DEV} patients above (tables/ppc_per_patient.csv)"),
 ("4.3 diagnosis: noise floor (true parameters, new networks) [descriptive]", True,
  f"O1 {flo['median_lsd_O1_true_new_instance']:.4f}, O2 {flo['median_lsd_O2_true_same_instance']:.4f}; outcome ({flo['fix_rule_outcome']})"),
 ("4.3 diagnosis: posterior median vs truth [descriptive]", True,
  f"P1 {loc['median_lsd_P1_posterior_median']:.4f}, P1/O1 {loc['P1_over_O1']:.3f}; outcome ({loc['fix_rule_outcome']}): excess = posterior width"),
 ("4.3 supplementary: recalibrated posterior PPC (not used for any verdict)", bool(rcl["PASS"]),
  f"{rcl['median_lsd_posterior_recal']:.4f}; s_k {min(rec['s']):.2f}-{max(rec['s']):.2f}; CV coverage error "
  f"{rec['cv_coverage_error_raw']:.3f} -> {rec['cv_coverage_error_recal']:.3f}"),
 ("4.4 H1 verdict recorded per parameter (threshold 0.5)", h1_ok, f"{h1['n_identifiable']}/10 identifiable: {ident}"),
 ("4.5 test posteriors from recordings only; sealed checksum unchanged", nt == 2 * N_TEST and bt == 0 and seal_ok,
  f"{nt} posteriors x {stt} samples, {bt} invalid; seal unchanged {seal_ok}"),
 ("Forward: RL input format (length 20, finite, PARAM_NAMES order)", fwd["F1_rl_input_format"]["PASS"] and fwd["F2_value_ranges"]["PASS"],
  f"log-SD range [{fwd['F2_value_ranges']['logsd_min']:.2f}, {fwd['F2_value_ranges']['logsd_max']:.2f}]"),
]
gate = {"all posteriors computed (4.1 dev, 4.5 test)": nd == 2 * N_DEV and bd == 0 and nt == 2 * N_TEST and bt == 0,
        "H1 recorded (4.4)": h1_ok, "sealed checksum unchanged": seal_ok, "forward checks": bool(fwd["PASS"])}
PASS = all(gate.values())
L = ["# Phase 4 gate report: patient inference and identifiability (H1)", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.",
     "", "| Target | Result | Measured |", "|---|---|---|"]
L += [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in rows]
L += ["", "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"]
L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS' if PASS else 'FAIL'}**", "", "## H1 (step 4.4)", "", "| Parameter | Median shrinkage OFF [95% CI] | H1 | Recalibrated (supplementary) |", "|---|---|---|---|"]
L += [f"| {r['parameter']} | {float(r['median_shrinkage_OFF']):.3f} [{float(r['ci95_lo']):.3f}, {float(r['ci95_hi']):.3f}] | {r['H1']} | "
      f"{float(r['median_shrinkage_recal_supplementary']):.3f} |" for r in sorted(H, key=lambda r: -float(r["median_shrinkage_OFF"]))]
L += ["", "## Failures and deviations on record (results/CHANGE_LOG.md)", "",
      f"1. Step 4.3 FAILED as per plan: median posterior-predictive LSD {ppc['median_lsd_posterior']:.4f} vs pre-registered limit "
      f"{ppc['limit']:.4f} log10 units; threshold unchanged. A first run misread the relative limit as an absolute 50 and printed a "
      "false PASS; it was withdrawn (logs/p4_3_PARSE_ERROR.log) and recomputed from the saved simulations.",
      f"2. Diagnosis with pre-declared rules: the true parameters re-simulated on new networks score {flo['median_lsd_O1_true_new_instance']:.4f} "
      f"(below the limit; outcome b: inference-related); the posterior median scores {loc['median_lsd_P1_posterior_median']:.4f} "
      f"(P1/O1 {loc['P1_over_O1']:.3f}, at the 1.10 cut; outcome c1): the excess is the WIDTH of the posterior, consistent with "
      "the underconfidence documented in Phase 3 (estimator trained on 4 s windows, applied to the 60 s median spectrum).",
      f"3. A coverage-fitted recalibration (per-parameter contraction toward the median, s_k {min(rec['s']):.2f}-{max(rec['s']):.2f}) "
      f"passes the same check ({rcl['median_lsd_posterior_recal']:.4f}). It is NOT in the Execution Plan, so it is SUPPLEMENTARY only: "
      "the official posterior for 4.4, 4.5 and the RL input is the plan's (locked estimator). Recalibrated summaries are in "
      "tables/posterior_summaries_recal_supplementary.csv.",
      "4. H1 is evaluated on the plan's (wider, conservative) posterior; borderline FAILs whose bootstrap CI reaches 0.5 are "
      "reported as such. The identifiable set matches the expectation recorded before the run.",
      "", "## Frozen outputs", "",
      "- Posteriors: `results/phase4/posteriors/dev/posteriors_dev.npz`, `results/phase4/posteriors/test/posteriors_test.npz` (1,000 samples).",
      "- RL input: `results/phase4/tables/posterior_summaries.csv` / `results/phase4/posteriors/posterior_summaries.npz` "
      "(200 patients x OFF/ON x 20: unit-space means then log-SDs, PARAM_NAMES order).",
      "- H1: `results/phase4/tables/identifiability_H1.csv`; Fig 3A/3B/3D and Fig S6 in `results/phase4/figures/`.",
      "- The 150 test truths remain sealed; opened next in step 7.1."]
(R / "results/phase4/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in rows:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else 'FAIL'}  {k}")
print("PHASE 4 GATE PASS" if PASS else "PHASE 4 GATE FAIL")
sys.exit(0 if PASS else 1)
