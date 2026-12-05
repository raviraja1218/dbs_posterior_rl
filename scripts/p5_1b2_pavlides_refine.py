"""Step 5.1b remedy: fix the two diagnosed causes of the 5.1b FAIL; criteria unchanged.

5.1b FAIL (results/phase5/logs/p5_1b_FAIL.log): C1 false (2/50 fits with non-finite fresh error), C3 false (median
difference 5.7 points > 5 at the coarse grid value 0.792). Rules, written before this runs (CHANGE_LOG):
  R1 (C1 cause) a fit with any non-finite fresh error is a FIT FAILURE: listed with its cause (target without a beta
     peak -> norm_err undefined by construction; otherwise a model candidate failing on a fresh draw). Fit failures
     are excluded from the calibration set, for the spiking AND the Pavlides medians (same patients). Phase 1's
     pre-specification ("fit failures are listed") applies; the original C1 FAIL stays on record.
  R2 (C3 cause) the 12 % grid spacing is too coarse where the curve is steep. On the R1 set, recompute the coarse
     best index k from the saved runs, then search 41 log-spaced gains between GRID[k-1] and GRID[k+1] (Pavlides runs,
     same 21 s / measure; JAX key 9,600,001; no-DBS powers reused from the saved runs). g* = argmin |median difference|.
     C2/C3 judged exactly as before (interior of the coarse grid; |difference| <= 0.05).
Outputs: configs/phase5_pavlides_dbs.yaml (overwritten only if C2 and C3 pass), results/phase5/metrics/
         pavlides_calibration_refined.json, results/phase5/figures/pavlides_gain_refined.{pdf,png}
"""
import json
import os
import pathlib
import subprocess
import sys
import traceback

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT
N_PAT = 2 if DEV else 50
T_MS, BURN = (3000, 1000) if DEV else (21000, 1000)
N_NET = 3
GRID = np.geomspace(0.5, 50, 21)
OUT = pathlib.Path("/tmp/p5_pav_dev") if DEV else R / "data/p5_pavlides"


def beta_power(lfp):
    from scipy import signal
    x = lfp[:, BURN:] - lfp[:, BURN:].mean(1, keepdims=True)
    f, P = signal.welch(x, fs=1000.0, nperseg=1000, noverlap=500, axis=1)
    m = (f >= 13) & (f <= 30)
    return np.trapezoid(P[:, m], f[m], axis=1)


def part_refine(keep, fine):
    import jax
    import dbsrl.evaluation.meanfield_fit as mff
    from dbsrl.simulator.meanfield_pavlides import PavlidesModel, PV_NAMES
    pm = PavlidesModel(); spec = mff.pavlides_spec(pm)
    Z = np.stack([json.loads((OUT / f"fit_{i:02d}.json").read_text())["params_z"] for i in keep])
    P = spec.decode(Z); gi = list(PV_NAMES).index("dbs_gain")
    PP = np.repeat(P, len(fine), 0); PP[:, gi] = np.tile(fine, len(keep))
    _, l1 = pm.run(PP, T_MS, jax.random.PRNGKey(9_600_001), dbs_amp=300.0, dbs_freq=130.0)
    l1 = np.asarray(l1, np.float64)
    np.savez(OUT / "pavlides_refine.npz", beta_dbs=beta_power(l1).reshape(len(keep), len(fine)), fine=fine,
             keep=np.array(keep), finite=np.isfinite(l1).all(1).reshape(len(keep), len(fine)))


if __name__ == "__main__" and "--part" in sys.argv:
    try:
        a = json.loads(sys.argv[sys.argv.index("--part") + 1]); part_refine(a["keep"], np.array(a["fine"]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
fits = [json.loads((OUT / f"fit_{i:02d}.json").read_text()) for i in range(N_PAT)]
bad = [i for i, f in enumerate(fits) if not np.isfinite(f["fresh_errors"]).all()]
print(f"R1 fit failures (non-finite fresh error): {len(bad)}/{N_PAT}")
for i in bad:
    t = fits[i]["target"]
    cause = "target has no beta peak (norm_err undefined)" if t.get("beta_peak_freq") is None else "model candidate failed on a fresh draw"
    print(f"    {fits[i]['patient_id']}: fresh errors {fits[i]['fresh_errors']}; target beta peak {t.get('beta_peak_freq')}, "
          f"exponent {t.get('aperiodic_exponent')}; cause: {cause}")
keep = [i for i in range(N_PAT) if i not in bad]
sn, sd = np.load(OUT / "spiking_none.npz"), np.load(OUT / "spiking_dbs.npz")
red_s_all = 1 - sd["beta"].reshape(N_PAT, N_NET).mean(1) / sn["beta"].reshape(N_PAT, N_NET).mean(1)
pr = np.load(OUT / "pavlides_runs.npz")
red_p_all = 1 - pr["beta_dbs"] / pr["beta_off"][:, None]
red_s = red_s_all[keep]; med_s = float(np.median(red_s))
med_c = np.median(red_p_all[keep], 0); k = int(np.argmin(np.abs(med_c - med_s)))
C2 = 0 < k < len(GRID) - 1
print(f"R1 calibration set: {len(keep)} patients; spiking median reduction {med_s * 100:.1f}%; "
      f"coarse best gain {GRID[k]:.3f} (index {k}), difference {abs(med_c[k] - med_s) * 100:.1f} points")
fine = np.geomspace(GRID[max(k - 1, 0)], GRID[min(k + 1, len(GRID) - 1)], 41)
cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part",
       json.dumps({"keep": keep, "fine": fine.tolist()})] + (["--dev"] if DEV else [])
rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
if rc != 0:
    sys.exit(f"refine run failed with return code {rc}")
rf = np.load(OUT / "pavlides_refine.npz")
red_f = 1 - rf["beta_dbs"] / pr["beta_off"][keep][:, None]
med_f = np.median(red_f, 0); j = int(np.argmin(np.abs(med_f - med_s))); g = float(fine[j])
d = float(abs(med_f[j] - med_s)); C3 = d <= 0.05; finite = bool(rf["finite"].all())
PASS = C2 and C3 and finite
print(f"R2 refined search: {len(fine)} gains in [{fine[0]:.3f}, {fine[-1]:.3f}]; g* = {g:.4f}: Pavlides median "
      f"{med_f[j] * 100:.1f}% vs spiking {med_s * 100:.1f}% (difference {d * 100:.1f} points); runs finite {finite}")
print(f"C1 (original, on record) False; C2 interior {C2}; C3 within 5 points {C3}")
import yaml  # noqa: E402
if PASS and not DEV:
    (R / "configs/phase5_pavlides_dbs.yaml").write_text(yaml.safe_dump({
        "model": "pavlides2015 (src/dbsrl/simulator/meanfield_pavlides.py)", "dbs_gain": g,
        "rule": "5.1b rule on the fit-success set (R1), refined search between the coarse neighbours (R2); "
                "CHANGE_LOG step 5.1b remedy", "calibration_patients": len(keep),
        "fit_failures": [fits[i]["patient_id"] for i in bad], "median_beta_reduction_spiking": med_s,
        "median_beta_reduction_pavlides_at_gain": float(med_f[j]),
        "fit_procedure": "meanfield_fit.fit_spec(pavlides_spec(PavlidesModel()), quicklook.six_features(clean LFP), seed)",
        "created_by": "scripts/p5_1b2_pavlides_refine.py"}, sort_keys=False))
pv.write_json(R / "results/phase5/metrics/pavlides_calibration_refined.json", {
    "fit_failures": [{"patient_id": fits[i]["patient_id"], "fresh_errors": fits[i]["fresh_errors"],
                      "target_beta_peak_freq": fits[i]["target"].get("beta_peak_freq")} for i in bad],
    "calibration_patients": len(keep), "median_reduction_spiking": med_s, "coarse_index": k, "fine_grid": fine.tolist(),
    "median_reduction_pavlides_fine": med_f.tolist(), "dbs_gain": g, "difference": d, "C2_interior": C2,
    "C3_within_0.05": bool(C3), "PASS": PASS,
    "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=1100, params={}, extra={"step": "5.1b remedy"},
                                       require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(GRID, med_c * 100, "o-", color="#9ecae1", ms=3, lw=1, label="Coarse grid (median)")
ax.plot(fine, med_f * 100, color="#2171b5", lw=1.3, label="Refined search (median)")
ax.axhline(med_s * 100, color="#333333", lw=1.0, ls="--", label=f"Spiking model median ({len(keep)} patients)")
ax.axvline(g, color="#c0392b", lw=0.9, ls=":"); ax.text(g, 0.98, f" gain {g:.3f}", color="#c0392b", fontsize=7, va="top",
                                                         transform=ax.get_xaxis_transform())
ax.set_xscale("log"); ax.set_xlabel("Pavlides DBS gain (input per uA/cm$^2$)"); ax.set_ylabel("Beta reduction, 130 Hz DBS (%)")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22))
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase5/figures/pavlides_gain_refined.{ext}")
print("STEP 5.1b REMEDY PASS" if PASS else "STEP 5.1b REMEDY FAIL")
