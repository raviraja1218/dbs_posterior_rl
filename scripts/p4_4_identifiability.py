"""Step 4.4: identifiability analysis (H1).

Rule (Execution Plan 4.4; PREREGISTRATION rows printed first, their numbers govern):
  a parameter is IDENTIFIABLE if its median posterior shrinkage across the 50 dev patients (OFF) is >= 0.5;
  shrinkage = 1 - posterior variance / prior variance, in unit space (prior U(0,1): variance 1/12).
  The H1 verdict is recorded per parameter as PASS (identifiable) or FAIL; both outcomes are valid results.
Posterior used: the plan's posterior, i.e. the locked Phase 3 estimator's output from step 4.1 (posteriors_dev.npz).
The recalibrated posterior (step 4.3 remedy, a deviation) is SUPPLEMENTARY only: its shrinkage is reported beside the
verdict, never used for it. Bootstrap 95% CI of the median (2,000 resamples of
patients, numpy seed 104) and z-score summaries are descriptive, not part of the verdict.
Safety: if the PREREGISTRATION rows for 4.4/H1 name a companion criterion (z-score, coverage, ON state, a different
threshold), the script stops before any verdict so the rule can be implemented exactly as written.
Outputs: results/phase4/tables/identifiability_H1.csv, results/phase4/figures/shrinkage_bars.{pdf,png} (Fig 3D),
         results/phase4/metrics/identifiability_H1.json
"""
import csv
import json
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
THRESH = 0.5
lines = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines()]
rows = [l for l in lines if re.match(r"\|\s*4\.4\s*\|", l) or re.search(r"\bH1\b", l)]
print("PREREGISTRATION rows for 4.4 / H1:")
for l in rows:
    print("   ", l)
if not rows:
    print("   (none found) -> Execution Plan rule applies: median OFF shrinkage >= 0.5")
txt = " ".join(rows).lower()
nums = {float(x) for x in re.findall(r"(?<![\d.])(0\.\d+|1\.0+)(?![\d.])", txt)}
companion = [w for w in ("z-score", "z score", "|z|", "coverage", " on ", "both states", "mean shrinkage") if w in f" {txt} "]
if rows and (THRESH not in nums or companion or len(nums - {THRESH}) > 0):
    print(f"STOP: the pre-registered row differs from the plan rule (numbers {sorted(nums)}, terms {companion}).")
    print("Paste this output; the rule will be implemented exactly as the row states. No verdict computed.")
    sys.exit(2)

official = "raw"
Praw = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
recf = R / "results/phase4/posteriors/dev/posteriors_dev_recal.npz"
Prec = np.load(recf) if recf.exists() else Praw
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
prior = Prior(); names = list(prior.names)
N = Praw["samples_unit_off"].shape[0]
assert [str(i) for i in Praw["patient_id"]] == [str(i) for i in D["patient_id"]][:N]
truth = np.clip(prior.to_unit(D["theta_off"][:N]), 0, 1)
shr = lambda u: 1.0 - u.var(axis=1) / (1.0 / 12.0)                                  # (patients, 10)
S = {"raw": shr(Praw["samples_unit_off"].astype(np.float64)), "recalibrated": shr(Prec["samples_unit_off"].astype(np.float64))}
U_off = Praw["samples_unit_off"].astype(np.float64)
z = (U_off.mean(1) - truth) / U_off.std(1)
rng = np.random.default_rng(104); B = rng.integers(0, N, size=(2000, N))
expect_strong, expect_weak = {"g_gpe_stn", "I_gpe_app", "noise_sd"}, {"g_stn_gpe", "I_stn_bias"}
out = []
for k, n in enumerate(names):
    so = S[official][:, k]; med = float(np.median(so))
    lo, hi = np.percentile(np.median(so[B], axis=1), [2.5, 97.5])
    out.append({"parameter": n, "posterior": official, "median_shrinkage_OFF": med, "ci95_lo": float(lo), "ci95_hi": float(hi),
                "threshold": THRESH, "identifiable": med >= THRESH, "H1": "PASS" if med >= THRESH else "FAIL",
                "median_shrinkage_recal_supplementary": float(np.median(S["recalibrated"][:, k])),
                "mean_z": float(z[:, k].mean()), "sd_z": float(z[:, k].std(ddof=1)),
                "phase3_expectation": "strong" if n in expect_strong else ("weak" if n in expect_weak else "-")})
T_ = R / "results/phase4/tables"; F = R / "results/phase4/figures"
with open(T_ / "identifiability_H1.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=104, params={},
                            extra={"step": "4.4", "threshold": THRESH, "posterior": official, "prereg_rows": rows},
                            require_clean=not DEV)
n_id = sum(r["identifiable"] for r in out)
pv.write_json(R / "results/phase4/metrics/identifiability_H1.json", {
    "threshold": THRESH, "posterior": official, "n_identifiable": n_id,
    "identifiable": [r["parameter"] for r in out if r["identifiable"]],
    "not_identifiable": [r["parameter"] for r in out if not r["identifiable"]], "provenance": meta})

# Fig 3D: shrinkage per parameter, sorted, threshold line
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
o = sorted(out, key=lambda r: r["median_shrinkage_OFF"])
y = np.arange(len(o))
fig, ax = plt.subplots(figsize=(3.5, 2.9))
col = ["#2b5c8a" if r["identifiable"] else "#b8b8b8" for r in o]
ax.barh(y, [r["median_shrinkage_OFF"] for r in o], color=col, height=0.65)
ax.errorbar([r["median_shrinkage_OFF"] for r in o], y, xerr=[[r["median_shrinkage_OFF"] - r["ci95_lo"] for r in o],
            [r["ci95_hi"] - r["median_shrinkage_OFF"] for r in o]], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.5)
if recf.exists():
    ax.scatter([r["median_shrinkage_recal_supplementary"] for r in o], y, marker="o", s=14, facecolors="none",
               edgecolors="#333333", linewidths=0.8, zorder=3, label="Recalibrated posterior (supplementary)")
ax.axvline(THRESH, color="#c0392b", lw=0.9, ls="--")
ax.text(THRESH, len(o) - 0.35, " threshold 0.5", color="#c0392b", fontsize=7, va="bottom")
ax.set_yticks(y); ax.set_yticklabels([r["parameter"] for r in o])
ax.set_xlim(min(0, min(r["ci95_lo"] for r in o) - 0.02), 1.0); ax.set_ylim(-0.6, len(o) + 0.2)
ax.set_xlabel("Median posterior shrinkage, OFF (n = 50 dev patients)")
from matplotlib.patches import Patch  # noqa: E402
h = [Patch(color="#2b5c8a", label="Identifiable (H1 PASS)"), Patch(color="#b8b8b8", label="Not identifiable (H1 FAIL)")]
if recf.exists():
    h += ax.get_legend_handles_labels()[0]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=1, borderaxespad=0)
for ext in ("pdf", "png"):
    fig.savefig(F / f"shrinkage_bars.{ext}")

print("\nposterior used for the verdict: raw (plan, locked estimator); recalibrated = supplementary")
print("parameter        shrinkage [95% CI]      recal   mean z   H1     Phase 3 expectation")
for r in sorted(out, key=lambda r: -r["median_shrinkage_OFF"]):
    print(f"{r['parameter']:<15} {r['median_shrinkage_OFF']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]   "
          f"{r['median_shrinkage_recal_supplementary']:.3f}   {r['mean_z']:+.2f}   {r['H1']:<5}  {r['phase3_expectation']}")
print(f"identifiable: {n_id}/10")
print("STEP 4.4 DONE (H1 recorded per parameter)")
