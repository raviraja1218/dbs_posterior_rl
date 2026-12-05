"""Step 5.1b: calibrate the Pavlides DBS gain on the development patients, before any controller is trained.

Pre-specified in Phase 1 (completion doc, "Pre-specified for later phases" 1): the Pavlides 2015 mean-field model is
the H4 "different world" of Phase 7, and its DBS gain is calibrated on development patients first.
Definitions (CHANGE_LOG step 5.1b, written before the run):
  fit        each dev patient's Pavlides model = src/dbsrl/evaluation/meanfield_fit.fit_spec(pavlides_spec(
             PavlidesModel()), target, seed) with its locked defaults (NC 256, R 10, K 3, 20 s, 5 finals x 5 fresh
             draws): exactly the Phase 1 F3 procedure, reused unchanged in Phase 7 (H4) for the test patients.
             target = quicklook.six_features of the patient's clean OFF LFP (cohort_dev lfp_off): the same feature
             function and signal type as F3. Fit seed = 1100 + patient index (JAX keys 1,100,000+).
  spiking    the same patients' 130 Hz effect in the locked spiking model: true OFF parameters, 3 new networks each
             (seeds 9,400,000+), 21 s with and without continuous DBS at A_max = 300 uA/cm2 (common noise key
             9,500,000), first 1 s dropped; reduction = 1 - mean beta power (DBS) / mean beta power (none), beta power
             = Welch (1 s Hann) 13-30 Hz power of the clean LFP proxy.
  Pavlides   each fitted model, 21 s, no DBS and 130 Hz DBS at 300 uA/cm2 with gain g on the grid
             geomspace(0.5, 50, 21) (contains the default 5), common JAX key 9,600,000; same reduction measure.
  rule       g* = the grid value minimizing |median_patients(Pavlides reduction(g)) - median_patients(spiking reduction)|.
  criteria   C1 all 50 fits complete with finite error on every fresh draw (as F3a); C2 g* is not at a grid edge;
             C3 |median difference at g*| <= 0.05. Descriptive: fits within tolerance (max normalised error <= 1).
Outputs: configs/phase5_pavlides_dbs.yaml, data/p5_pavlides/ (per-patient fits, runs), results/phase5/tables/
         pavlides_fits_dev.csv, results/phase5/metrics/pavlides_calibration.json, results/phase5/figures/pavlides_gain.{pdf,png}
"""
import csv
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT
N_PAT = 2 if DEV else 50
FITKW = dict(NC=8, R=1, K=1, T_ms=3000) if DEV else {}
T_MS, BURN = (3000, 1000) if DEV else (21000, 1000)
N_NET = 3
GRID = np.geomspace(0.5, 50, 21)
OUT = pathlib.Path("/tmp/p5_pav_dev") if DEV else R / "data/p5_pavlides"; OUT.mkdir(parents=True, exist_ok=True)


def beta_power(lfp):
    from scipy import signal
    x = lfp[:, BURN:] - lfp[:, BURN:].mean(1, keepdims=True)
    f, P = signal.welch(x, fs=1000.0, nperseg=1000, noverlap=500, axis=1)
    m = (f >= 13) & (f <= 30)
    return np.trapezoid(P[:, m], f[m], axis=1)


def part_fits():
    import dbsrl.evaluation.meanfield_fit as mff
    from dbsrl.evaluation import quicklook as q
    from dbsrl.simulator.meanfield_pavlides import PavlidesModel
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
    spec = mff.pavlides_spec(PavlidesModel())
    for i in range(N_PAT):
        f = OUT / f"fit_{i:02d}.json"
        if f.exists():
            continue
        t0 = time.time(); pid = str(D["patient_id"][i])
        target = q.six_features(np.asarray(D["lfp_off"][i], np.float64))
        r = mff.fit_spec(spec, target, seed=1100 + i, **FITKW)
        r.update(patient_id=pid, target={k: (None if v is None else float(v)) for k, v in target.items()},
                 seed=1100 + i, wall_s=time.time() - t0)
        f.write_text(json.dumps(r))
        print(f"    fit {i + 1}/{N_PAT} {pid}: max normalised error {r['max_normalised_error']:.2f} "
              f"(within tolerance {r['fitted']}), {r['wall_s']:.0f} s", flush=True)


def part_spiking(cond):
    import jax
    from dbsrl.simulator import network as nw
    from dbsrl.simulator import structure as ss
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
    th = np.repeat(D["theta_off"][:N_PAT].astype(np.float32), N_NET, 0)
    seeds = 9_400_000 + np.arange(len(th))
    net = nw.Network(); st, ij = net.init(ss.stack_instances(seeds), th)
    amp = 300.0 if cond == "dbs" else 0.0
    st, _, lfp, _ = net.run(st, ij, th, T_MS, jax.random.PRNGKey(9_500_000), dbs_amp=amp,
                            dbs_freq=130.0 if amp > 0 else 0.0, noise=True)
    lfp = np.asarray(lfp, np.float64)
    np.savez(OUT / f"spiking_{cond}.npz", beta=beta_power(lfp), finite=np.isfinite(lfp).all(1), seeds=seeds)


def part_pavlides():
    import jax
    import dbsrl.evaluation.meanfield_fit as mff
    from dbsrl.simulator.meanfield_pavlides import PavlidesModel, PV_NAMES
    pm = PavlidesModel(); spec = mff.pavlides_spec(pm)
    Z = np.stack([json.loads((OUT / f"fit_{i:02d}.json").read_text())["params_z"] for i in range(N_PAT)])
    P = spec.decode(Z); gi = list(PV_NAMES).index("dbs_gain")
    key = jax.random.PRNGKey(9_600_000)
    _, l0 = pm.run(P, T_MS, key)
    b0 = beta_power(np.asarray(l0, np.float64))
    PP = np.repeat(P, len(GRID), 0); PP[:, gi] = np.tile(GRID, N_PAT)
    _, l1 = pm.run(PP, T_MS, key, dbs_amp=300.0, dbs_freq=130.0)
    b1 = beta_power(np.asarray(l1, np.float64)).reshape(N_PAT, len(GRID))
    np.savez(OUT / "pavlides_runs.npz", beta_off=b0, beta_dbs=b1, grid=GRID,
             finite=np.isfinite(np.asarray(l1)).all(1).reshape(N_PAT, len(GRID)))


if __name__ == "__main__" and "--part" in sys.argv:
    p = sys.argv[sys.argv.index("--part") + 1]
    try:
        {"fits": part_fits, "spiking_none": lambda: part_spiking("none"), "spiking_dbs": lambda: part_spiking("dbs"),
         "pavlides": part_pavlides}[p]()
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.search(r"Pavlides|H4", l)]
print("PREREGISTRATION rows mentioning Pavlides/H4:"); [print("   ", l) for l in row] or print("    (none)")
t0 = time.time()
for p in ("fits", "spiking_none", "spiking_dbs", "pavlides"):
    if p.startswith("spiking") and (OUT / f"spiking_{p.split('_')[1]}.npz").exists():
        continue
    print(f"  stage {p} ...", flush=True)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part", p] + (["--dev"] if DEV else [])
    rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
    if rc != 0:
        sys.exit(f"stage {p} failed with return code {rc} (resumable: rerun the script)")
    print(f"  stage {p} done, {(time.time() - t0) / 60:.1f} min", flush=True)

fits = [json.loads((OUT / f"fit_{i:02d}.json").read_text()) for i in range(N_PAT)]
C1 = all(np.isfinite(f["fresh_errors"]).all() for f in fits)
sn, sd = np.load(OUT / "spiking_none.npz"), np.load(OUT / "spiking_dbs.npz")
red_s = 1 - sd["beta"].reshape(N_PAT, N_NET).mean(1) / sn["beta"].reshape(N_PAT, N_NET).mean(1)
pr = np.load(OUT / "pavlides_runs.npz")
red_p = 1 - pr["beta_dbs"] / pr["beta_off"][:, None]                     # (patients, grid)
med_s = float(np.median(red_s)); med_p = np.median(red_p, 0)
k = int(np.argmin(np.abs(med_p - med_s))); g = float(GRID[k])
C2 = 0 < k < len(GRID) - 1
C3 = abs(med_p[k] - med_s) <= 0.05
PASS = C1 and C2 and C3 and bool(sn["finite"].all() and sd["finite"].all() and pr["finite"].all())
n_tol = int(sum(f["fitted"] for f in fits))

T_ = R / "results/phase5/tables"; M = R / "results/phase5/metrics"; F = R / "results/phase5/figures"
for d in (T_, M, F):
    d.mkdir(parents=True, exist_ok=True)
with open(T_ / "pavlides_fits_dev.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["patient_id", "max_normalised_error", "within_tolerance", "fresh_errors", "spiking_reduction",
                f"pavlides_reduction_at_g{g:.3f}"] + [f"z{j}" for j in range(len(fits[0]["params_z"]))])
    for i, f in enumerate(fits):
        w.writerow([f["patient_id"], f["max_normalised_error"], f["fitted"], f["fresh_errors"], red_s[i], red_p[i, k]]
                   + f["params_z"])
import yaml  # noqa: E402
cfg = {"model": "pavlides2015 (src/dbsrl/simulator/meanfield_pavlides.py)", "dbs_gain": g,
       "rule": "grid value of geomspace(0.5, 50, 21) minimizing |median Pavlides - median spiking 130 Hz beta reduction| "
               "over the 50 dev patients (CHANGE_LOG step 5.1b)",
       "median_beta_reduction_spiking": med_s, "median_beta_reduction_pavlides_at_gain": float(med_p[k]),
       "fit_procedure": "meanfield_fit.fit_spec(pavlides_spec(PavlidesModel()), quicklook.six_features(clean LFP), seed)",
       "created_by": "scripts/p5_1b_pavlides_dbs.py"}
if not DEV:
    (R / "configs/phase5_pavlides_dbs.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
pv.write_json(M / "pavlides_calibration.json", {
    "dbs_gain": g, "grid": GRID.tolist(), "median_reduction_pavlides_by_gain": med_p.tolist(),
    "median_reduction_spiking": med_s, "spiking_reduction_per_patient": red_s.tolist(), "C1_fits_complete": C1,
    "C2_interior": C2, "C3_within_0.05": bool(C3), "fits_within_tolerance": n_tol, "n_patients": N_PAT, "PASS": PASS,
    "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=1100, params={}, extra={"step": "5.1b"},
                                       require_clean=not DEV)})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(3.5, 2.6))
q25, q75 = np.percentile(red_p, [25, 75], 0)
ax.fill_between(GRID, q25 * 100, q75 * 100, color="#9ecae1", lw=0, label="Pavlides model, IQR over patients")
ax.plot(GRID, med_p * 100, color="#2171b5", lw=1.2, label="Pavlides model, median")
ax.axhspan(*(np.percentile(red_s, [25, 75]) * 100), color="#dddddd", lw=0, label="Spiking model, IQR")
ax.axhline(med_s * 100, color="#333333", lw=1.0, ls="--", label="Spiking model, median")
ax.axvline(g, color="#c0392b", lw=0.9, ls=":"); ax.text(g, ax.get_ylim()[1], f" gain {g:.2f}", color="#c0392b", fontsize=7, va="top")
ax.set_xscale("log"); ax.set_xlabel("Pavlides DBS gain (input per uA/cm$^2$)")
ax.set_ylabel("Beta reduction, 130 Hz DBS (%)")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22))
for ext in ("pdf", "png"):
    fig.savefig(F / f"pavlides_gain.{ext}")

print(f"fits: {N_PAT}/{N_PAT} complete, finite on all fresh draws {C1}; within tolerance (max error <= 1): {n_tol}/{N_PAT}")
print(f"spiking 130 Hz beta reduction, median over dev patients: {med_s * 100:.1f}% (IQR {np.percentile(red_s, 25) * 100:.1f}-{np.percentile(red_s, 75) * 100:.1f}%)")
print(f"Pavlides gain g* = {g:.3f} (grid index {k}/{len(GRID) - 1}): median reduction {med_p[k] * 100:.1f}% "
      f"(difference {abs(med_p[k] - med_s) * 100:.1f} points)")
print(f"C1 fits complete {C1}; C2 interior {C2}; C3 within 5 points {bool(C3)}")
print("STEP 5.1b PASS" if PASS else "STEP 5.1b FAIL")
