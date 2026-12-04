"""Step 4.3 FAIL diagnosis: the noise floor of the posterior predictive check.

The 4.3 check re-simulates each patient on a NEW network instance with new simulator and device noise. Even the
patient's TRUE parameters would then not reproduce its spectrum exactly. This script measures that floor:
  O1 oracle, new instance: each dev patient's TRUE OFF parameters, 10 re-simulations on new network seeds
     (7,300,000+), new device noise (7,400,000+), simulator keys 7,500,000+
  O2 oracle, same instance: TRUE parameters on the patient's OWN network seed, 5 re-simulations with new simulator
     and device noise (isolates the share of the floor due to noise alone)
Same 61 s / device layer / 15-window median log spectrum / LSD as step 4.3; same relative limit.
Fix rule, fixed before this runs (CHANGE_LOG):
  (a) if the O1 median LSD is at or above the limit, the pre-registered criterion lies below the simulator's own
      floor: no inference can pass it; 4.3 stays FAILED and the PPC is reported relative to the floor;
  (b) otherwise the excess is inference-related and is diagnosed further before any change.
Outputs: data/p4_ppc_floor/*.npz, results/phase4/metrics/ppc_floor.json, results/phase4/tables/ppc_floor_per_patient.csv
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.features import log_spectrum  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
N_PAT, N_O1, N_O2, T, BURN, JOB = (2, 2, 2, 9000, 1000, 4) if DEV else (50, 10, 5, 61000, 1000, 500)
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
C = np.load(R / "data/p3_features/cohort_features.npz")
ppc = json.loads((R / "results/phase4/metrics/ppc.json").read_text())
LIMIT = ppc["limit"]
ids = [str(i) for i in D["patient_id"]][:N_PAT]
th = D["theta_off"][:N_PAT].astype(np.float32)
theta = np.concatenate([np.repeat(th, N_O1, 0), np.repeat(th, N_O2, 0)])
owner = np.concatenate([np.repeat(np.arange(N_PAT), N_O1), np.repeat(np.arange(N_PAT), N_O2)])
kind = np.array(["O1"] * (N_PAT * N_O1) + ["O2"] * (N_PAT * N_O2))
K = len(theta)
net = np.where(kind == "O1", 7_300_000 + np.arange(K), np.asarray(D["network_seed"])[owner])
devs = 7_400_000 + np.arange(K)
cfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
OUT = pathlib.Path("/tmp/p4_floor_dev") if DEV else R / "data/p4_ppc_floor"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = pathlib.Path("/tmp/p4_floor_jobs"); JOBS.mkdir(exist_ok=True)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={},
                            extra={"step": "4.3 floor", "T_ms": T, "O1_reps": N_O1, "O2_reps": N_O2,
                                   "network_seed_base_O1": 7_300_000, "device_seed_base": 7_400_000,
                                   "key_seed_base": 7_500_000}, require_clean=not DEV)
t0 = time.time(); starts = list(range(0, K, JOB))
for j, s in enumerate(starts):
    f = OUT / f"job{j:03d}.npz"
    if f.exists():
        continue
    e = min(s + JOB, K)
    job, out = JOBS / f"job{j}.npz", JOBS / f"out{j}.npz"
    np.savez(job, theta=theta[s:e], network_seeds=net[s:e], T_ms=T, burn_ms=BURN, key_seed=7_500_000 + j)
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
    np.savez_compressed(f, log_spectrum=Ls, ok=ok, kind=kind[s:e], owner=owner[s:e], network_seed=net[s:e],
                        meta=json.dumps(meta))
    job.unlink(); out.unlink()
    print(f"  job {j + 1}/{len(starts)} done, {(time.time() - t0) / 60:.1f} min", flush=True)
Z = [np.load(OUT / f"job{j:03d}.npz") for j in range(len(starts))]
Ls = np.concatenate([z["log_spectrum"] for z in Z]); ok = np.concatenate([z["ok"] for z in Z])
pat = C["dev_L_off"][:N_PAT]
lsd = lambda a, b: np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
post = {r["patient_id"]: r["median_lsd_posterior"] for r in csv.DictReader((R / "results/phase4/tables/ppc_per_patient.csv").read_text().splitlines())}
rows = []
for i, p in enumerate(ids):
    o1 = lsd(Ls[(owner == i) & (kind == "O1") & ok], pat[i]); o2 = lsd(Ls[(owner == i) & (kind == "O2") & ok], pat[i])
    rows.append({"patient_id": p, "median_lsd_O1_true_new_instance": float(np.median(o1)),
                 "median_lsd_O2_true_same_instance": float(np.median(o2)), "median_lsd_posterior": float(post[p]),
                 "posterior_over_O1": float(post[p]) / float(np.median(o1))})
O1 = float(np.median([r["median_lsd_O1_true_new_instance"] for r in rows]))
O2 = float(np.median([r["median_lsd_O2_true_same_instance"] for r in rows]))
PO = float(np.median([r["median_lsd_posterior"] for r in rows]))
ratio = float(np.median([r["posterior_over_O1"] for r in rows]))
outcome = "a" if O1 >= LIMIT else "b"
T_ = R / "results/phase4/tables"
with open(T_ / "ppc_floor_per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pv.write_json(R / "results/phase4/metrics/ppc_floor.json", {
    "limit": LIMIT, "median_lsd_posterior": PO, "median_lsd_O1_true_new_instance": O1,
    "median_lsd_O2_true_same_instance": O2, "median_ratio_posterior_over_O1": ratio, "fix_rule_outcome": outcome,
    "n_simulations": int(K), "n_nonfinite": int((~ok).sum()), "provenance": meta})
print(f"limit (50% of between-patient median): {LIMIT:.4f} log10 units")
print(f"O2 true parameters, patient's own network, new noise: median LSD {O2:.4f}")
print(f"O1 true parameters, new network instance:             median LSD {O1:.4f}")
print(f"posterior predictive (step 4.3):                      median LSD {PO:.4f}  (median ratio to O1: {ratio:.3f})")
print(f"fix rule outcome: ({outcome}) " + ("criterion lies below the simulator's own floor; 4.3 stays FAILED"
                                          if outcome == "a" else "excess is inference-related; diagnose further"))
print("PPC FLOOR DIAGNOSIS DONE")
