"""Step 4.3 FAIL diagnosis, part 2 (floor rule outcome (b)): location vs width of the posterior.

The floor diagnosis showed that the posterior-predictive LSD (0.120) exceeds the oracle floor O1 (0.095, true
parameters on new network instances) by about 22%. That excess has two possible inference-related sources:
  location: the posterior centre is off the true parameters, or
  width:    the centre is right but the draws are spread too widely (posterior underconfidence; documented in
            Phase 3, where the estimator is trained on 4 s windows and applied to the 60 s median spectrum).
Test: P1 = each dev patient's posterior MEDIAN (per parameter, unit space, mapped back) re-simulated 10 times on new
network instances (network seeds 7,600,000+, device 7,700,000+, keys 7,800,000+), same pipeline as 4.3 and O1.
Descriptive extra: Spearman between the per-patient excess (posterior / O1) and the posterior width (mean unit-space SD).
Rule, fixed before this runs (CHANGE_LOG):
  (c1) P1 median <= 1.10 x O1 median: the centre is as good as the truth; the excess is posterior width. 4.3 stays
       FAILED; the Phase 3 estimator (locked) is not changed; reported as a documented limitation;
  (c2) otherwise the centre is biased; diagnose per parameter before any change.
Outputs: data/p4_ppc_location/*.npz, results/phase4/metrics/ppc_location.json, results/phase4/tables/ppc_location_per_patient.csv
"""
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.features import log_spectrum  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
N_PAT, N_REP, T, BURN, JOB = (2, 2, 9000, 1000, 4) if DEV else (50, 10, 61000, 1000, 500)
P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
C = np.load(R / "data/p3_features/cohort_features.npz")
LIMIT = json.loads((R / "results/phase4/metrics/ppc.json").read_text())["limit"]
FL = {r["patient_id"]: r for r in csv.DictReader((R / "results/phase4/tables/ppc_floor_per_patient.csv").read_text().splitlines())}
ids = [str(i) for i in P["patient_id"]][:N_PAT]
U = P["samples_unit_off"][:N_PAT]
med_phys = Prior().from_unit(np.median(U, axis=1)).astype(np.float32)          # (patients, 10)
width = U.std(axis=1).mean(axis=1)                                             # mean unit-space SD per patient
theta = np.repeat(med_phys, N_REP, 0); owner = np.repeat(np.arange(N_PAT), N_REP); K = len(theta)
net = 7_600_000 + np.arange(K); devs = 7_700_000 + np.arange(K)
cfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
OUT = pathlib.Path("/tmp/p4_loc_dev") if DEV else R / "data/p4_ppc_location"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = pathlib.Path("/tmp/p4_loc_jobs"); JOBS.mkdir(exist_ok=True)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={},
                            extra={"step": "4.3 location", "T_ms": T, "reps": N_REP, "network_seed_base": 7_600_000,
                                   "device_seed_base": 7_700_000, "key_seed_base": 7_800_000}, require_clean=not DEV)
t0 = time.time(); starts = list(range(0, K, JOB))
for j, s in enumerate(starts):
    f = OUT / f"job{j:03d}.npz"
    if f.exists():
        continue
    e = min(s + JOB, K)
    job, out = JOBS / f"job{j}.npz", JOBS / f"out{j}.npz"
    np.savez(job, theta=theta[s:e], network_seeds=net[s:e], T_ms=T, burn_ms=BURN, key_seed=7_800_000 + j)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(R / "scripts/sim_worker.py"), str(job), str(out)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for attempt, extra in ((1, {}), (2, {}), (3, {"JAX_PLATFORMS": "cpu"})):
        if subprocess.run(cmd, env={**env, **extra}).returncode == 0:
            break
    else:
        sys.exit(f"job {j} failed")
    d = np.load(out); ok = d["V_ok"] & d["lfp_finite"]
    Ls = np.full((e - s, 100), np.nan, np.float32)
    for i in range(e - s):
        if ok[i]:
            Ls[i] = log_spectrum(rec.device_recording(d["lfp"][i], cfg, np.random.default_rng(int(devs[s + i]))))
    np.savez_compressed(f, log_spectrum=Ls, ok=ok, owner=owner[s:e], network_seed=net[s:e], meta=json.dumps(meta))
    job.unlink(); out.unlink()
    print(f"  job {j + 1}/{len(starts)} done, {(time.time() - t0) / 60:.1f} min", flush=True)
Z = [np.load(OUT / f"job{j:03d}.npz") for j in range(len(starts))]
Ls = np.concatenate([z["log_spectrum"] for z in Z]); ok = np.concatenate([z["ok"] for z in Z])
pat = C["dev_L_off"][:N_PAT]
lsd = lambda a, b: np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
rows = []
for i, p in enumerate(ids):
    p1 = float(np.median(lsd(Ls[(owner == i) & ok], pat[i])))
    o1 = float(FL[p]["median_lsd_O1_true_new_instance"]); po = float(FL[p]["median_lsd_posterior"])
    rows.append({"patient_id": p, "median_lsd_O1_truth": o1, "median_lsd_P1_posterior_median": p1,
                 "median_lsd_posterior_draws": po, "P1_over_O1": p1 / o1, "draws_over_O1": po / o1,
                 "posterior_width_unit_sd": float(width[i])})
O1 = float(np.median([r["median_lsd_O1_truth"] for r in rows]))
P1 = float(np.median([r["median_lsd_P1_posterior_median"] for r in rows]))
PO = float(np.median([r["median_lsd_posterior_draws"] for r in rows]))
rho, pval = spearmanr([r["draws_over_O1"] for r in rows], [r["posterior_width_unit_sd"] for r in rows])
outcome = "c1" if P1 <= 1.10 * O1 else "c2"
with open(R / "results/phase4/tables/ppc_location_per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pv.write_json(R / "results/phase4/metrics/ppc_location.json", {
    "limit": LIMIT, "median_lsd_O1_truth": O1, "median_lsd_P1_posterior_median": P1, "median_lsd_posterior_draws": PO,
    "P1_over_O1": P1 / O1, "rule_threshold": 1.10, "spearman_excess_vs_width": [float(rho), float(pval)],
    "fix_rule_outcome": outcome, "n_simulations": int(K), "n_nonfinite": int((~ok).sum()), "provenance": meta})
print(f"limit:                                       {LIMIT:.4f}")
print(f"O1 true parameters, new instance:            median LSD {O1:.4f}")
print(f"P1 posterior median, new instance:           median LSD {P1:.4f}  (P1/O1 = {P1 / O1:.3f}; rule cut 1.10)")
print(f"posterior draws (step 4.3):                  median LSD {PO:.4f}")
print(f"Spearman(excess over O1, posterior width):   rho {rho:+.2f}, p {pval:.3g}  (descriptive)")
print(f"non-finite simulations: {int((~ok).sum())}/{K}")
print(f"rule outcome: ({outcome}) " + ("centre as good as truth; excess = posterior width; 4.3 stays FAILED"
                                       if outcome == "c1" else "centre biased; diagnose per parameter"))
print("PPC LOCATION DIAGNOSIS DONE")
