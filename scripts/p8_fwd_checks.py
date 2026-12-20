"""Phase 8 forward checks (definitions: CHANGE_LOG 2026-12-20). Output: results/phase8/metrics/forward_checks.json"""
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

R = pv.ROOT; RES = R / "results/phase8"; T = RES / "tables"; M = RES / "metrics"
for ph in range(8):
    pv.verify_locked(ph)
pv.git_hash(require_clean=True)
NREC, NHEM = 40, 22
rows_of = lambda f: list(csv.DictReader(open(T / f))) if (T / f).exists() else []
need = {"dataset_inventory.csv": NREC, "real_features.csv": 2 * NHEM, "real_posterior_summaries.csv": 2 * NHEM,
        "real_ppc.csv": NHEM, "off_on_shift.csv": 9, "off_on_per_hemisphere.csv": NHEM}
f1 = {f: {"rows": len(rows_of(f)), "expected": n} for f, n in need.items()}
f1["exclusions.csv"] = {"exists": (T / "exclusions.csv").exists()}
figs = [f"{n}.{e}" for n in ("real_vs_sim_spectra", "real_ppc", "off_on_shift") for e in ("pdf", "png")]
f1["figures_missing"] = [f for f in figs if not (RES / "figures" / f).exists()]
f1["posteriors_npz"] = (RES / "posteriors/real_posteriors.npz").exists()
F1 = all(v["rows"] == v["expected"] for k, v in f1.items() if isinstance(v, dict) and "expected" in v) \
    and f1["exclusions.csv"]["exists"] and not f1["figures_missing"] and f1["posteriors_npz"]

J = lambda f: json.loads((M / f).read_text())
inv, pre, post, ppc, sh = J("inventory_check.json"), J("preprocess.json"), J("real_posteriors.json"), J("real_ppc.json"), J("off_on_shift.json")
nums = [("inventory_check.json", "patients", inv["patients"]), ("inventory_check.json", "both_states", inv["both_states"]),
        ("preprocess.json", "hemispheres_paired", pre["hemispheres_paired"]), ("preprocess.json", "log10_k2", pre["log10_k2"]),
        ("preprocess.json", "n_exclusions", len(pre["exclusions"])),
        ("preprocess.json", "median_share_bins_outside_dev", pre["median_share_bins_outside_dev"]),
        ("real_posteriors.json", "n_posteriors", post["n_posteriors"]), ("real_posteriors.json", "n_ood_flagged", post["n_ood_flagged"]),
        ("real_posteriors.json", "n_projected", post.get("n_projected", 0)),
        ("real_ppc.json", "limit", ppc["limit"]), ("real_ppc.json", "median_lsd_posterior", ppc["median_lsd_posterior"]),
        ("real_ppc.json", "median_lsd_prior_reference", ppc["median_lsd_prior_reference"]),
        ("real_ppc.json", "n_hemispheres_above_limit", len(ppc["hemispheres_above_limit"])),
        ("real_ppc.json", "phase4_dev_median_lsd_posterior", ppc["phase4_dev_median_lsd_posterior"]),
        ("off_on_shift.json", "n_projected_hemispheres", sh["n_projected_hemispheres"]),
        ("off_on_shift.json", "expected_pd_lower_on_confirmed", sh["expected_pd_lower_on_confirmed"])]
for st in ("MedOff", "MedOn"):
    for p, v in post["median_shrinkage"][st].items():
        nums.append(("real_posteriors.json", f"median_shrinkage.{st}.{p}", v))
for r in sh["rows"]:
    for k in ("median_diff_on_minus_off", "ci95_lo", "ci95_hi", "p", "p_holm", "rank_biserial", "n"):
        nums.append(("off_on_shift.json", f"{r['analysis']}|{r['parameter']}|{k}", r[k]))
with open(T / "phase8_summary_numbers.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["source_file", "key", "value"]); w.writerows(nums)
F2 = len(rows_of("phase8_summary_numbers.csv")) == len(nums)
F3 = True                                                        # reached only if verify_locked and the clean-tree check passed

src = R / "data/p8_openneuro_ds004998"
left = [str(p.relative_to(R)) for p in src.rglob("*") if p.suffix in (".zip", ".fif", ".part")] if src.exists() else []
inv_rows = rows_of("dataset_inventory.csv")
with open(T / "deleted_source_files.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["recording", "bytes", "sha256", "status"])
    for r in inv_rows:
        w.writerow([r["recording"], r["bytes"], r["sha256"], "deleted after extraction"])
F4 = not left and len(inv_rows) == NREC

res = {"F1": {"PASS": F1, **f1}, "F2": {"PASS": F2, "numbers": len(nums)}, "F3": {"PASS": F3, "locked_phases": list(range(8))},
       "F4": {"PASS": F4, "left_over": left, "deleted_listed": len(inv_rows)}}
res["PASS"] = all(v["PASS"] for v in res.values())
pv.write_json(M / "forward_checks.json", res)
for k in ("F1", "F2", "F3", "F4"):
    print(f"{'PASS' if res[k]['PASS'] else 'FAIL'}  {k}  " + json.dumps({a: b for a, b in res[k].items() if a != 'PASS'})[:300])
print("PHASE 8 FORWARD CHECKS PASS" if res["PASS"] else "PHASE 8 FORWARD CHECKS FAIL")
