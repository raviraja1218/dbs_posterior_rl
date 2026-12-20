"""Step 8.5: paired MedOff vs MedOn test on posterior means (unit space) of g_stn_gpe, g_gpe_stn and pd.
Definitions: CHANGE_LOG 2026-12-20 step 8.5 (written before the run).
outputs    results/phase8/tables/off_on_shift.csv, tables/off_on_per_hemisphere.csv, metrics/off_on_shift.json,
           figures/off_on_shift.{pdf,png}"""
import csv
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

R = pv.ROOT; RES = R / "results/phase8"
for ph in range(8):
    pv.verify_locked(ph)
pv.git_hash(require_clean=True)
P = np.load(RES / "posteriors/real_posteriors.npz")
keys = [str(k) for k in P["keys"]]; names = [str(n) for n in P["param_names"]]; mean = P["mean_unit"]
status = [str(s) for s in P["sampling_status"]]
PARS = ["g_stn_gpe", "g_gpe_stn", "pd"]; col = [names.index(p) for p in PARS]
idx = {k: i for i, k in enumerate(keys)}
hemis = sorted({k.rsplit("|", 1)[0] for k in keys})
off = np.array([mean[idx[h + "|MedOff"], col] for h in hemis]); on = np.array([mean[idx[h + "|MedOn"], col] for h in hemis])
proj = np.array([status[idx[h + "|MedOff"]] != "rejection_ok" or status[idx[h + "|MedOn"]] != "rejection_ok" for h in hemis])
subj = np.array([h.split("|")[0] for h in hemis])
with open(RES / "tables/off_on_per_hemisphere.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["subject", "hemisphere", "projected_either_state"] + [f"{p}_{s}" for p in PARS for s in ("off", "on", "diff")])
    for i, h in enumerate(hemis):
        w.writerow(h.split("|") + [bool(proj[i])] + [round(float(v), 5) for j in range(3) for v in (off[i, j], on[i, j], on[i, j] - off[i, j])])


def analyse(Off, On, label):
    d = On - Off; out = []
    rng = np.random.default_rng(4003)
    B = rng.integers(0, len(d), (10_000, len(d)))
    for j, p in enumerate(PARS):
        dj = d[:, j]; nz = dj[dj != 0]
        rk = stats.rankdata(np.abs(nz)); wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
        res = stats.wilcoxon(dj, alternative="two-sided") if len(nz) else None
        boot = np.median(dj[B], axis=1)
        out.append({"analysis": label, "parameter": p, "n": len(dj), "median_off": float(np.median(Off[:, j])),
                    "median_on": float(np.median(On[:, j])), "median_diff_on_minus_off": float(np.median(dj)),
                    "ci95_lo": float(np.percentile(boot, 2.5)), "ci95_hi": float(np.percentile(boot, 97.5)),
                    "W": float(res.statistic) if res else np.nan, "p": float(res.pvalue) if res else 1.0,
                    "rank_biserial": float((wp - wm) / (wp + wm)) if len(nz) else 0.0, "n_lower_on": int((dj < 0).sum())})
    ps = np.array([o["p"] for o in out]); order = np.argsort(ps); m = len(ps); holm = np.empty(m); run = 0.0
    for r_, k in enumerate(order):
        run = max(run, min(1.0, (m - r_) * ps[k])); holm[k] = run
    for o, h in zip(out, holm):
        o["p_holm"] = float(h); o["significant"] = bool(h < 0.05)
        o["direction"] = "lower in MedOn" if o["median_diff_on_minus_off"] < 0 else ("higher in MedOn" if o["median_diff_on_minus_off"] > 0 else "none")
    return out


rows = analyse(off, on, "primary: hemisphere")
us = sorted(set(subj))
po = np.array([off[subj == u].mean(0) for u in us]); pn = np.array([on[subj == u].mean(0) for u in us])
rows += analyse(po, pn, "sensitivity: per patient")
rows += analyse(off[~proj], on[~proj], "sensitivity: projected excluded")
with open(RES / "tables/off_on_shift.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pd_prim = [r for r in rows if r["analysis"].startswith("primary") and r["parameter"] == "pd"][0]
expected_met = pd_prim["significant"] and pd_prim["direction"] == "lower in MedOn"
pv.write_json(RES / "metrics/off_on_shift.json", {
    "rows": rows, "n_hemispheres": len(hemis), "n_patients": len(us), "n_projected_hemispheres": int(proj.sum()),
    "projected_hemispheres": [h for h, p in zip(hemis, proj) if p], "expected_pd_lower_on_confirmed": bool(expected_met),
    "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=4003, params={}, extra={"step": "8.5"},
                                       require_clean=True)})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for j, (ax, p) in enumerate(zip(axes, PARS)):
    for i in range(len(hemis)):
        ax.plot([0, 1], [off[i, j], on[i, j]], color="#9e9e9e" if proj[i] else "#3182bd", lw=0.8,
                ls="--" if proj[i] else "-", marker="o", ms=3, mfc="white" if proj[i] else "#3182bd")
    ax.plot([0, 1], [np.median(off[:, j]), np.median(on[:, j])], color="#d55e00", lw=2, label="median")
    r = rows[j]
    ax.set_xticks([0, 1], ["MedOff", "MedOn"]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{p}\nΔ {r['median_diff_on_minus_off']:+.3f}, Holm p {r['p_holm']:.3g}, r {r['rank_biserial']:+.2f}")
axes[0].set_ylabel("Posterior mean (unit space)")
axes[0].plot([], [], color="#3182bd", marker="o", ms=3, label="hemisphere")
axes[0].plot([], [], color="#9e9e9e", ls="--", marker="o", ms=3, mfc="white", label="projected (8.4)")
axes[0].legend(loc="lower left")
fig.suptitle(f"Medication shift in inferred parameters, {len(hemis)} hemispheres / {len(us)} patients (two-sided Wilcoxon, Holm over 3)",
             x=0.01, ha="left", fontsize=9)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/off_on_shift.{ext}")
for r in rows:
    print(f"{r['analysis']:34s} {r['parameter']:9s} n {r['n']:2d}  off {r['median_off']:.3f} on {r['median_on']:.3f}  "
          f"Δ {r['median_diff_on_minus_off']:+.3f} [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]  p {r['p']:.3g}  Holm {r['p_holm']:.3g}  "
          f"r {r['rank_biserial']:+.2f}  lower-on {r['n_lower_on']}/{r['n']}  {'SIG' if r['significant'] else 'ns'}")
print(f"projected hemispheres (8.4): {int(proj.sum())} {[h for h, p in zip(hemis, proj) if p]}")
print(f"expected direction (pd lower in MedOn, primary): {'CONFIRMED' if expected_met else 'NOT confirmed'}")
print("STEP 8.5 PASS (verdict, effect size and CI recorded)")
