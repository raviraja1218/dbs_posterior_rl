"""Step 4.3 remedy: fix the diagnosed cause (posterior underconfidence) and re-judge 4.3 under the UNCHANGED limit.

Diagnosis (p4_3b, p4_3c): the true parameters pass (O1 0.0947), the posterior median nearly matches them
(P1 0.1042, P1/O1 1.100, rule c1), so the excess comes from the WIDTH of the posterior draws: the Phase 3 estimator
(locked, not changed) is trained on 4 s windows and applied to the 15-window 60 s median spectrum, so it is
underconfident on patients.
Remedy (fixed before it runs; CHANGE_LOG): a post-hoc recalibration layer on top of the locked estimator.
  Per parameter k, draws are contracted toward the per-patient posterior median in unit space,
      u' = clip(m + s_k (u - m), 0, 1),   s_k in [0.20, 1.00] (step 0.01; s_k <= 1 = sharpen only),
  with s_k chosen ONLY by marginal coverage of the dev patients' TRUE parameters (OFF and ON, 100 posteriors):
  minimise mean |coverage - nominal| over central intervals at 50/68/90/95%. The PPC plays no part in choosing s_k.
  Honesty check: 5-fold cross-validation over patients (folds fixed by numpy seed 103) gives held-out coverage.
Rule, fixed now:
  (r1) all s_k >= 0.95: no underconfidence to remove; no remedy; 4.3 stays FAILED as the final result;
  (r2) otherwise the recalibrated posterior is ADOPTED as the official Phase 4 posterior (4.4, 4.5, RL) if its
       cross-validated coverage error is below that of the raw posterior; this is decided by coverage alone,
       before and regardless of the PPC; then 4.3 is re-run on it (50 recalibrated draws per patient, same pick
       indices as 4.3, numpy seed 101; network seeds 7,900,000+, device 8,000,000+, keys 8,100,000+) and judged
       with the SAME rule and limit as 4.3: median over patients of per-patient median LSD < 0.1184.
  The original 4.3 FAIL stays on record either way.
Outputs: results/phase4/metrics/recalibration.json, results/phase4/tables/recalibration_coverage.csv,
         results/phase4/posteriors/dev/posteriors_dev_recal.npz, data/p4_ppc_recal/*.npz,
         results/phase4/metrics/ppc_recal.json, results/phase4/tables/ppc_recal_per_patient.csv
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
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.features import log_spectrum  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
N_PAT, N_DRAW, T, BURN, JOB, FOLDS = (2, 2, 9000, 1000, 4, 2) if DEV else (50, 50, 61000, 1000, 500, 5)
LEVELS = np.array([0.50, 0.68, 0.90, 0.95]); GRID = np.round(np.arange(0.20, 1.0001, 0.01), 2)
prior = Prior(); names = list(prior.names)
P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
ids = [str(i) for i in P["patient_id"]][:N_PAT]
assert ids == [str(i) for i in D["patient_id"]][:N_PAT]
U = {c: P[f"samples_unit_{c}"][:N_PAT].astype(np.float64) for c in ("off", "on")}
TU = {c: np.clip(prior.to_unit(D[f"theta_{c}"][:N_PAT]), 0, 1) for c in ("off", "on")}
Uall = np.concatenate([U["off"], U["on"]]); Tall = np.concatenate([TU["off"], TU["on"]])   # (2N, S, 10), (2N, 10)
pid = np.concatenate([np.arange(N_PAT), np.arange(N_PAT)])
M = np.median(Uall, axis=1, keepdims=True)

def shrink(u, m, s):
    return np.clip(m + s * (u - m), 0.0, 1.0)

def coverage(u, t):                                    # u (n, S), t (n,) -> coverage at each level
    out = []
    for L in LEVELS:
        lo, hi = np.quantile(u, [(1 - L) / 2, (1 + L) / 2], axis=1)
        out.append(np.mean((t >= lo) & (t <= hi)))
    return np.array(out)

def fit_s(idx, k):
    errs = [np.mean(np.abs(coverage(shrink(Uall[idx, :, k], M[idx, :, k], s), Tall[idx, k]) - LEVELS)) for s in GRID]
    return float(GRID[int(np.argmin(errs))])

s = np.array([fit_s(np.arange(len(Uall)), k) for k in range(10)])
fold = np.random.default_rng(103).permutation(N_PAT) % FOLDS
cv_raw, cv_cal, rows = [], [], []
for k in range(10):
    err_raw, err_cal = [], []
    for f in range(FOLDS):
        tr = np.where(fold[pid] != f)[0]; te = np.where(fold[pid] == f)[0]
        sk = fit_s(tr, k)
        err_raw.append(np.abs(coverage(Uall[te, :, k], Tall[te, k]) - LEVELS))
        err_cal.append(np.abs(coverage(shrink(Uall[te, :, k], M[te, :, k], sk), Tall[te, k]) - LEVELS))
    cr, cc = float(np.mean(err_raw)), float(np.mean(err_cal)); cv_raw.append(cr); cv_cal.append(cc)
    cov_raw = coverage(Uall[:, :, k], Tall[:, k]); cov_cal = coverage(shrink(Uall[:, :, k], M[:, :, k], s[k]), Tall[:, k])
    rows.append({"parameter": names[k], "s": s[k], **{f"cov{int(L * 100)}_raw": float(c) for L, c in zip(LEVELS, cov_raw)},
                 **{f"cov{int(L * 100)}_recal": float(c) for L, c in zip(LEVELS, cov_cal)},
                 "cv_err_raw": cr, "cv_err_recal": cc})
CV_RAW, CV_CAL = float(np.mean(cv_raw)), float(np.mean(cv_cal))
branch = "r1" if np.all(s >= 0.95) else "r2"
adopt = (branch == "r2" and CV_CAL < CV_RAW) or (DEV and "--force-adopt" in sys.argv)   # force: staging test only
T_ = R / "results/phase4/tables"
with open(T_ / "recalibration_coverage.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=103, params={},
                            extra={"step": "4.3 remedy", "levels": LEVELS.tolist(), "grid": [0.20, 1.00, 0.01],
                                   "folds": FOLDS, "network_seed_base": 7_900_000, "device_seed_base": 8_000_000,
                                   "key_seed_base": 8_100_000}, require_clean=not DEV)
pv.write_json(R / "results/phase4/metrics/recalibration.json", {
    "param_names": names, "s": s.tolist(), "cv_coverage_error_raw": CV_RAW, "cv_coverage_error_recal": CV_CAL,
    "branch": branch, "adopted": bool(adopt), "provenance": meta})
print("parameter        s     cov90 raw->recal   cov50 raw->recal   CV err raw->recal")
for r in rows:
    print(f"{r['parameter']:<15} {r['s']:.2f}   {r['cov90_raw']:.2f} -> {r['cov90_recal']:.2f}       "
          f"{r['cov50_raw']:.2f} -> {r['cov50_recal']:.2f}       {r['cv_err_raw']:.3f} -> {r['cv_err_recal']:.3f}")
print(f"mean cross-validated coverage error: raw {CV_RAW:.3f}, recalibrated {CV_CAL:.3f}")
print(f"branch ({branch}); recalibrated posterior adopted: {adopt}")
if not adopt:
    print("NO REMEDY: 4.3 stays FAILED as final; raw posterior remains official"); print("STEP 4.3 REMEDY DONE"); sys.exit(0)

# adopted: write the official recalibrated dev posteriors (OFF and ON)
out = {"patient_id": P["patient_id"][:N_PAT], "param_names": P["param_names"], "s": s}
for c in ("off", "on"):
    m = np.median(U[c], axis=1, keepdims=True)
    uc = shrink(U[c], m, s[None, None, :]).astype(np.float32)
    out[f"samples_unit_{c}"] = uc; out[f"samples_phys_{c}"] = prior.from_unit(uc).astype(np.float32)
recf = R / "results/phase4/posteriors/dev/posteriors_dev_recal.npz"
np.savez_compressed(recf, **out, meta=json.dumps(meta))

# re-run 4.3 on the recalibrated posterior, same rule and limit
PPC = json.loads((R / "results/phase4/metrics/ppc.json").read_text()); LIMIT = PPC["limit"]
pick = np.random.default_rng(101).choice(out["samples_phys_off"].shape[1], size=N_DRAW, replace=False)
theta = out["samples_phys_off"][:, pick].reshape(-1, 10).astype(np.float32)
owner = np.repeat(np.arange(N_PAT), N_DRAW); K = len(theta)
net = 7_900_000 + np.arange(K); devs = 8_000_000 + np.arange(K)
cfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
OUT = pathlib.Path("/tmp/p4_recal_dev") if DEV else R / "data/p4_ppc_recal"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = pathlib.Path("/tmp/p4_recal_jobs"); JOBS.mkdir(exist_ok=True)
t0 = time.time(); starts = list(range(0, K, JOB))
for j, s0 in enumerate(starts):
    f = OUT / f"job{j:03d}.npz"
    if f.exists():
        continue
    e = min(s0 + JOB, K)
    job, o = JOBS / f"job{j}.npz", JOBS / f"out{j}.npz"
    np.savez(job, theta=theta[s0:e], network_seeds=net[s0:e], T_ms=T, burn_ms=BURN, key_seed=8_100_000 + j)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(R / "scripts/sim_worker.py"), str(job), str(o)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for attempt, extra in ((1, {}), (2, {}), (3, {"JAX_PLATFORMS": "cpu"})):
        if subprocess.run(cmd, env={**env, **extra}).returncode == 0:
            break
    else:
        sys.exit(f"job {j} failed")
    d = np.load(o); ok = d["V_ok"] & d["lfp_finite"]
    Ls = np.full((e - s0, 100), np.nan, np.float32)
    for i in range(e - s0):
        if ok[i]:
            Ls[i] = log_spectrum(rec.device_recording(d["lfp"][i], cfg, np.random.default_rng(int(devs[s0 + i]))))
    np.savez_compressed(f, log_spectrum=Ls, ok=ok, owner=owner[s0:e], network_seed=net[s0:e], meta=json.dumps(meta))
    job.unlink(); o.unlink()
    print(f"  job {j + 1}/{len(starts)} done, {(time.time() - t0) / 60:.1f} min", flush=True)
Z = [np.load(OUT / f"job{j:03d}.npz") for j in range(len(starts))]
Ls = np.concatenate([z["log_spectrum"] for z in Z]); ok = np.concatenate([z["ok"] for z in Z])
pat = np.load(R / "data/p3_features/cohort_features.npz")["dev_L_off"][:N_PAT]
lsd = lambda a, b: np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
prow = []
for i, p in enumerate(ids):
    prow.append({"patient_id": p, "n_valid_draws": int(((owner == i) & ok).sum()),
                 "median_lsd_posterior_recal": float(np.median(lsd(Ls[(owner == i) & ok], pat[i])))})
overall = float(np.median([r["median_lsd_posterior_recal"] for r in prow])); PASS = overall < LIMIT
with open(T_ / "ppc_recal_per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)
pv.write_json(R / "results/phase4/metrics/ppc_recal.json", {
    "limit": LIMIT, "median_lsd_posterior_recal": overall, "median_lsd_posterior_raw": PPC["median_lsd_posterior"],
    "patients_above_limit": int(sum(r["median_lsd_posterior_recal"] >= LIMIT for r in prow)),
    "n_simulations": int(K), "n_nonfinite": int((~ok).sum()), "PASS": bool(PASS), "provenance": meta})
print(f"limit (unchanged):                  {LIMIT:.4f}")
print(f"raw posterior (original 4.3, FAIL): {PPC['median_lsd_posterior']:.4f}")
print(f"recalibrated posterior:             {overall:.4f}   patients above limit: "
      f"{sum(r['median_lsd_posterior_recal'] >= LIMIT for r in prow)}/{N_PAT}")
print(f"non-finite simulations: {int((~ok).sum())}/{K}")
print("STEP 4.3 REMEDY PASS" if PASS else "STEP 4.3 REMEDY FAIL")
