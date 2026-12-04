"""Step 4.2: posteriors vs the development patients' true parameters (all metrics, written before interpretation).

Definitions (CHANGE_LOG step 4.2, written before the run), per parameter, patient and state (OFF, ON), unit scale:
  shrinkage      1 - posterior variance / prior variance (prior v2 is uniform on the unit cube: variance 1/12)
  z-score        (posterior mean - truth) / posterior SD
  error          |posterior mean - truth| (unit scale; also physical units)
  coverage       truth inside the central 50% / 90% posterior interval
  across patients: median shrinkage, mean and SD of z, median error, Spearman rho (posterior mean vs truth),
  50% / 90% coverage rates
outputs  results/phase4/tables/recovery_dev.csv (summary: parameter x state),
         results/phase4/tables/recovery_dev_per_patient.csv, results/phase4/figures/recovery_scatter.{pdf,png} (Fig 3B)
"""
import csv
import pathlib
import re
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*4\.2\s*\|", l.strip())]
print("PREREGISTRATION row 4.2:", row[0] if row else "(none found)")
prior = Prior(); names = list(prior.names)
P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
ids = [str(i) for i in P["patient_id"]]
assert ids == [str(i) for i in D["patient_id"]]
summary, per = [], []
res = {}
for st in ("off", "on"):
    S = P[f"samples_unit_{st}"].astype(float)                       # (patients, samples, 10)
    Sp = P[f"samples_phys_{st}"].astype(float)
    tru = prior.to_unit(D[f"theta_{st}"].astype(float)); tru_p = D[f"theta_{st}"].astype(float)
    m, sd = S.mean(1), S.std(1)
    shrink = 1 - sd ** 2 / (1 / 12)
    z = (m - tru) / sd
    err = np.abs(m - tru); err_p = np.abs(Sp.mean(1) - tru_p)
    c50 = (tru >= np.quantile(S, 0.25, 1)) & (tru <= np.quantile(S, 0.75, 1))
    c90 = (tru >= np.quantile(S, 0.05, 1)) & (tru <= np.quantile(S, 0.95, 1))
    res[st] = (m, tru, np.quantile(S, 0.05, 1), np.quantile(S, 0.95, 1))
    for j, n in enumerate(names):
        rho = stats.spearmanr(m[:, j], tru[:, j])
        summary.append({"parameter": n, "state": st.upper(), "median_shrinkage": np.median(shrink[:, j]),
                        "mean_z": z[:, j].mean(), "sd_z": z[:, j].std(ddof=1), "median_abs_error_unit": np.median(err[:, j]),
                        "median_abs_error_phys": np.median(err_p[:, j]), "spearman_rho": rho.statistic,
                        "spearman_p": rho.pvalue, "coverage50": c50[:, j].mean(), "coverage90": c90[:, j].mean()})
        for i, p in enumerate(ids):
            per.append({"patient_id": p, "state": st.upper(), "parameter": n, "truth_unit": tru[i, j],
                        "post_mean_unit": m[i, j], "post_sd_unit": sd[i, j], "shrinkage": shrink[i, j], "z": z[i, j],
                        "abs_error_unit": err[i, j], "abs_error_phys": err_p[i, j], "in50": bool(c50[i, j]),
                        "in90": bool(c90[i, j])})
T = R / "results/phase4/tables"; T.mkdir(parents=True, exist_ok=True)
for fname, rows in (("recovery_dev.csv", summary), ("recovery_dev_per_patient.csv", per)):
    with open(T / fname, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
m, tru, lo, hi = res["off"]
fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.4), sharex=True, sharey=True)
for j, ax in enumerate(axes.ravel()):
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, zorder=0)
    ax.errorbar(tru[:, j], m[:, j], yerr=[m[:, j] - lo[:, j], hi[:, j] - m[:, j]], fmt="o", ms=2.5, lw=0.6,
                color="#0072b2", ecolor="#9ecae1", capsize=0)
    r = [s for s in summary if s["parameter"] == names[j] and s["state"] == "OFF"][0]
    ax.set_title(f"{names[j]}  rho {r['spearman_rho']:.2f}")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
for ax in axes[1]:
    ax.set_xlabel("True value (prior unit scale)")
for ax in axes[:, 0]:
    ax.set_ylabel("Posterior mean")
fig.suptitle(f"Recovery for {len(ids)} development patients, OFF state (bars: central 90% posterior interval)",
             x=0.01, ha="left", fontsize=9)
fig.tight_layout()
F = R / "results/phase4/figures"; F.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(F / f"recovery_scatter.{ext}")
plt.close(fig)
pv.write_json(R / "results/phase4/metrics/recovery_dev.json",
              {"summary": summary, "n_patients": len(ids), "PASS": True,
               "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={}, require_clean=not DEV)})
print(f"{'parameter':11s} {'state':5s} {'shrink':>7s} {'mean z':>7s} {'sd z':>6s} {'err':>6s} {'rho':>6s} {'cov50':>6s} {'cov90':>6s}")
for s in summary:
    print(f"{s['parameter']:11s} {s['state']:5s} {s['median_shrinkage']:7.3f} {s['mean_z']:7.2f} {s['sd_z']:6.2f} "
          f"{s['median_abs_error_unit']:6.3f} {s['spearman_rho']:6.2f} {s['coverage50']:6.2f} {s['coverage90']:6.2f}")
complete = all(np.isfinite([s[k] for k in s if k not in ("parameter", "state")]).all() for s in summary)
print("all metrics computed for all parameters and both states:", complete)
print("STEP 4.2 PASS" if complete else "STEP 4.2 FAIL")
