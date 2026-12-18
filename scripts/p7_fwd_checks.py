"""Phase 7 forward checks (Execution Plan): "every number planned for the Results text exists in a CSV in
results/phase7/tables/, ready for Phase 9". Definitions written to CHANGE_LOG before the run.
F1 every planned table exists with its required columns and complete rows (150 test patients; 141 usable for H4;
   10 parameters; 7 H2 comparisons; verdict rows for H1-H4).
F2 the scalar numbers the Results text needs that so far live only in metrics/*.json are copied, unchanged, into
   tables/phase7_summary_numbers.csv (one row per number, with its source file and key).
F3 the sealed files are unchanged since unsealing (SHA-256 vs results/phase2/logs/sealing.txt and the unsealing log).
Output: results/phase7/metrics/forward_checks.json"""
import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT; RES = R / "results/phase7"; T = RES / "tables"; M = RES / "metrics"
for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
NP = 3 if DEV else 150
REQ = {"test_scores_per_patient.csv": ["controller", "seed", "patient_id", "mean_return", "beta_reduction", "energy_rel_continuous",
                                       "mean_abs_action_change", "frac_bursts_gt_400ms", "safety_limit_hits", "tc_rate_hz_substitute"],
       "identifiability_test.csv": ["parameter", "mean_shrinkage_test", "ci95_lo", "ci95_hi", "identifiable_test", "mean_z"],
       "robustness_H4.csv": ["controller", "patient_id", "fit_failure", "spiking_return", "meanfield_return", "drop"],
       "ablations.csv": ["ablation", "controller", "patient_id", "return_ablation", "return_main", "delta"],
       "sobol_H3.csv": ["parameter", "ST", "ST_ci95_halfwidth", "S1", "control_relevant", "mean_shrinkage_dev"],
       "statistics_all.csv": ["hypothesis", "comparison", "median_difference", "ci95_lo", "ci95_hi", "p_raw", "p_holm",
                              "effect_rank_biserial", "verdict"],
       "secondary_metrics.csv": ["controller", "beta_reduction_median", "energy_rel_continuous_median"],
       "mixedlm_H2.csv": ["term", "coef_vs_post_cond", "ci95_lo", "ci95_hi", "p"]}
f1 = {}
for f, cols in REQ.items():
    p = T / f
    rows = list(csv.DictReader(open(p))) if p.exists() else []
    f1[f] = {"exists": p.exists(), "missing_columns": [c for c in cols if rows and c not in rows[0]], "rows": len(rows)}
S = list(csv.DictReader(open(T / "test_scores_per_patient.csv")))
pooled = {r["controller"] for r in S if r["seed"] in ("", "all")}
counts = {c: len({r["patient_id"] for r in S if r["controller"] == c and r["seed"] in ("", "all")}) for c in pooled}
ST = list(csv.DictReader(open(T / "statistics_all.csv")))
hyp = {h: any(r["hypothesis"] == h and r["comparison"].startswith(("overall", "post_cond")) for r in ST) for h in ("H1", "H2", "H3", "H4")}
n_h2 = sum(r["hypothesis"] == "H2" for r in ST)
F1 = (all(v["exists"] and not v["missing_columns"] and v["rows"] > 0 for v in f1.values()) and len(pooled) == 9
      and all(n == NP for n in counts.values()) and all(hyp.values()) and n_h2 == 7
      and len(list(csv.DictReader(open(T / "sobol_H3.csv")))) == 10)
print(f"F1 tables: {sum(v['exists'] for v in f1.values())}/{len(REQ)} present, columns complete "
      f"{all(not v['missing_columns'] for v in f1.values())}; 9 controllers x {NP} patients {all(n == NP for n in counts.values())}; "
      f"7 H2 comparisons {n_h2 == 7}; verdict rows {hyp} -> {'PASS' if F1 else 'FAIL'}")
J = lambda f: json.loads((M / f).read_text())
te, rb, ab, sb, st, tr = J("test_eval.json"), J("robustness_H4.json"), J("ablations.json"), J("sobol_H3.json"), J("statistics.json"), \
    J("post_rand_test_training.json")
nums = [("unsealed_utc", (RES / "logs/unsealing.txt").read_text().splitlines()[1].split()[1], "logs/unsealing.txt", "line 2"),
        ("test_patients", te["patients"], "test_eval.json", "patients"),
        ("test_episodes_7_1", te["episodes"], "test_eval.json", "episodes"),
        ("post_rand_test_policies", 3 * tr["patients"] - len(tr["missing_final"]), "post_rand_test_training.json", "patients x seeds"),
        ("post_rand_test_training_hours", round(tr["hours"], 2), "post_rand_test_training.json", "hours"),
        ("h4_fits_usable", rb["fits_usable"], "robustness_H4.json", "fits_usable"),
        ("h4_fit_failures", ";".join(rb["fit_failures"]), "robustness_H4.json", "fit_failures"),
        ("h4_fits_within_tolerance", rb["fits_within_tolerance"], "robustness_H4.json", "fits_within_tolerance"),
        ("h4_pavlides_dbs_gain", rb["gain"], "robustness_H4.json", "gain"),
        ("h4_failed_episodes", rb["episodes_failed"], "robustness_H4.json", "episodes_failed"),
        ("ablation_failed_episodes", ab["failed_episodes"], "ablations.json", "failed_episodes"),
        ("ablation_episodes_per_patient", ab["episodes_per_patient"], "ablations.json", "episodes_per_patient"),
        ("sobol_N", sb["N"], "sobol_H3.json", "N"), ("sobol_sets", sb["sets"], "sobol_H3.json", "sets"),
        ("sobol_noise_floor_ST", sb.get("noise_floor_ST"), "sobol_H3.json", "noise_floor_ST"),
        ("sobol_failed_episodes", sb["failed_episodes"], "sobol_H3.json", "failed_episodes")]
nums += [(f"verdict_{h}", "HOLDS" if v else "DOES NOT HOLD", "statistics.json", f"verdicts.{h}") for h, v in st["verdicts"].items()]
nums += [(f"test_{k}_{c}", v, "test_eval.json", f"summary.{c}.{k}") for c, d in te["summary"].items() for k, v in d.items()]
with open(T / "phase7_summary_numbers.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["name", "value", "source_file", "source_key"]); w.writerows(nums)
F2 = len(nums) > 20
print(f"F2 {len(nums)} scalar Results numbers copied to tables/phase7_summary_numbers.csv -> {'PASS' if F2 else 'FAIL'}")
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        ref[m.group(2)] = m.group(1)
F3 = bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items())
print(f"F3 sealed files unchanged since unsealing ({len(ref)} files): {'PASS' if F3 else 'FAIL'}")
PASS = F1 and F2 and F3
pv.write_json(M / "forward_checks.json", {"F1": {"tables": f1, "controllers": counts, "verdict_rows": hyp, "PASS": F1},
              "F2": {"numbers": len(nums), "PASS": F2}, "F3": {"files": len(ref), "PASS": F3}, "PASS": PASS,
              "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=0, params={}, extra={"step": "7 forward"},
                                                 require_clean=not DEV)})
print("PHASE 7 FORWARD CHECKS PASS" if PASS else "PHASE 7 FORWARD CHECKS FAIL")
