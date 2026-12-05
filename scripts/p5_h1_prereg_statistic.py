"""Correction note for locked step 4.4 (no locked file is changed): the PREREGISTRATION H1 text defines identifiable as
shrinkage > 0.5 with shrinkage "averaged over patients" (mean); step 4.4 used the MEDIAN over patients and >= 0.5.
This recomputes H1 on the same locked posteriors (plan's raw posterior, dev OFF) with the pre-registered statistic
(mean, strict >) and prints both, plus the PREREGISTRATION H1 statement for the named parameters.
Output: results/corrections/h1_prereg_statistic.json (Phase 9 reports the pre-registered statistic; 4.4 values stay)."""
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
R = pv.ROOT
P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
names = [str(n) for n in P["param_names"]]
sh = 1.0 - P["samples_unit_off"].astype(np.float64).var(axis=1) / (1.0 / 12.0)
old = {r["parameter"]: r for r in csv.DictReader((R / "results/phase4/tables/identifiability_H1.csv").read_text().splitlines())}
rng = np.random.default_rng(106); B = rng.integers(0, len(sh), size=(2000, len(sh)))
rows = []
for k, n in enumerate(names):
    m = float(sh[:, k].mean()); lo, hi = np.percentile(sh[B, k].mean(1), [2.5, 97.5])
    rows.append({"parameter": n, "mean_shrinkage": m, "ci95": [float(lo), float(hi)], "identifiable_prereg": m > 0.5,
                 "median_shrinkage_4_4": float(old[n]["median_shrinkage_OFF"]), "H1_4_4": old[n]["H1"]})
named = {"g_stn_gpe": "STN-GPe coupling", "g_gpe_stn": "STN-GPe coupling", "g_ctx_stn": "cortical drive to STN", "pd": "dopamine loss"}
out = pathlib.Path(R / "results/corrections"); out.mkdir(parents=True, exist_ok=True)
pv.write_json(out / "h1_prereg_statistic.json", {"statistic": "mean over 50 dev patients (OFF), shrinkage > 0.5", "rows": rows,
              "n_identifiable_prereg": int(sum(r["identifiable_prereg"] for r in rows)),
              "prereg_H1_named": {n: [r for r in rows if r["parameter"] == n][0]["identifiable_prereg"] for n in named},
              "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=106, params={}, extra={"step": "H1 correction"},
                                                 require_clean=False)})
print("parameter        mean shrinkage [95% CI]   > 0.5   | 4.4 median, verdict")
for r in sorted(rows, key=lambda r: -r["mean_shrinkage"]):
    print(f"{r['parameter']:<15} {r['mean_shrinkage']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]   {str(r['identifiable_prereg']):<6} "
          f"| {r['median_shrinkage_4_4']:.3f}, {r['H1_4_4']}{'   <- verdict differs' if r['identifiable_prereg'] != (r['H1_4_4'] == 'PASS') else ''}")
print(f"identifiable under the pre-registered statistic: {sum(r['identifiable_prereg'] for r in rows)}/10")
print("PREREGISTRATION H1 names: " + "; ".join(f"{v} ({n}): {[r for r in rows if r['parameter'] == n][0]['identifiable_prereg']}" for n, v in named.items()))
