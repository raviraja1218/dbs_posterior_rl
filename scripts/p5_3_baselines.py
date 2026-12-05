"""Step 5.3: classical controllers on the spiking environment, tuned on the 50 dev patients only.

Definitions (CHANGE_LOG step 5.3, written before the run; src/dbsrl/control/baselines.py):
  controllers  continuous 130 Hz; single-threshold aDBS (Little 2013); dual-threshold aDBS (Velisar 2019); PI.
               Signal: s = mean of the last 4 normalized beta values (400 ms); thresholds = percentiles of the
               patient's own smoothed no-stimulation calibration series.
  grid         continuous A in {0.25, 0.5, 0.75, 1.0}                                                      (4)
               single     p_hi in {50, 60, 70, 75, 80} x A_on in {0.5, 0.75, 1.0}                           (15)
               dual       (p_lo, p_hi) in {(25,50), (40,60), (50,75), (60,80), (50,90)} x rho in {0.05, 0.1, 0.2}  (15)
               PI         p_hi (target) in {50, 75} x Kp in {0.5, 1, 2} x Ki in {0.5, 2}                     (12)
  evaluation   every setting on all 50 dev patients (true OFF parameters), 3 episodes each, 30 s (300 steps)
               after the 1 s burn-in + 2 s calibration; network seeds 9,700,000 + 3*patient + episode (the same for
               every setting); batches of 512 environments (the size verified in step 5.2; the last batch is padded
               with repeated jobs whose results are discarded, so one shape compiles), one batch per subprocess
               (standing rule; a segfault in the first in-process attempt is on record), up to 3 attempts per batch;
               episode seeds 9,800,000 + batch.
  score        main reward (lambda 0.5, mu 0.1); return = sum of rewards over the episode; per-patient mean over the
               3 episodes; setting score = mean over patients. Choice per controller: highest score; ties (within
               1e-9) -> lower mean energy.
  target       each controller runs on all 50 dev patients; tuning procedure and chosen values written down.
Outputs: results/phase5/tables/baseline_tuning.csv, configs/phase5_baselines.yaml, results/phase5/metrics/baseline_tuning.json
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
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.control.baselines import BaselineBank  # noqa: E402
from dbsrl.control.env_core import BatchedDBSEnv  # noqa: E402
from dbsrl.control.env_spiking import SpikingBackend  # noqa: E402

DEV = "--dev" in sys.argv
PART = "--batch" in sys.argv
R = pv.ROOT
if not PART:
    for ph in (0, 1, 2, 3, 4):
        pv.verify_locked(ph)
    pv.git_hash(require_clean=not DEV)
    row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*5\.3\s*\|", l.strip())]
    print("PREREGISTRATION row 5.3:", row[0] if row else "(none found)")
    assert DEV or (R / "configs/phase5_pavlides_dbs.yaml").exists(), "step 5.1b (Pavlides calibration) must come first"
GRID = ([{"controller": "continuous", "A": A} for A in (0.25, 0.5, 0.75, 1.0)]
        + [{"controller": "single", "p_hi": p, "A": A} for p in (50, 60, 70, 75, 80) for A in (0.5, 0.75, 1.0)]
        + [{"controller": "dual", "p_lo": lo, "p_hi": hi, "rho": r} for lo, hi in ((25, 50), (40, 60), (50, 75), (60, 80), (50, 90))
           for r in (0.05, 0.1, 0.2)]
        + [{"controller": "pi", "p_hi": p, "kp": kp, "ki": ki} for p in (50, 75) for kp in (0.5, 1.0, 2.0) for ki in (0.5, 2.0)])
N_PAT, N_EP, T, MAXB = (2, 1, 3, 5) if DEV else (50, 3, 300, 512)
KW = dict(burn_s=0.1, calib_s=0.4) if DEV else {}
if DEV:
    GRID = GRID[::9]
dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); th = D["theta_off"][:N_PAT].astype(np.float32)
pids = [str(p) for p in D["patient_id"][:N_PAT]]
jobs = [(s, p, e) for s in range(len(GRID)) for p in range(N_PAT) for e in range(N_EP)]
OUT = pathlib.Path("/tmp/p5_3_dev") if DEV else R / "data/p5_baselines"; OUT.mkdir(parents=True, exist_ok=True)
nb = int(np.ceil(len(jobs) / MAXB))


def batch_jobs(b):
    J = jobs[b * MAXB:(b + 1) * MAXB]; n_real = len(J)
    return J + [J[i % n_real] for i in range(MAXB - n_real)], n_real


def run_batch(b):
    J, n_real = batch_jobs(b); B = len(J)
    be = SpikingBackend(); be.set_network_seeds([9_700_000 + 3 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, th[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, **KW)
    env.reset(9_800_000 + b)
    bank = BaselineBank([GRID[s] for s, _, _ in J]); bank.reset(env)
    ret = np.zeros(B); pb = np.zeros(B); en = np.zeros(B); sm = np.zeros(B)
    for k in range(T):
        o, r, te, tr, inf = env.step(bank.act(env))
        ret += r; pb += np.nan_to_num(inf["pb"]); en += inf["energy"]; sm += -inf["terms"]["smooth"] / 0.1
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n_real]), ret=ret[:n_real], pb=pb[:n_real] / T,
             en=en[:n_real] / T, sm=sm[:n_real] / T, clip=env.clip_count[:n_real], failed=env.failed[:n_real])


if PART:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

t0 = time.time(); attempts = {}
for b in range(nb):
    f = OUT / f"batch_{b:03d}.npz"
    for att in (1, 2, 3):
        if f.exists():
            break
        attempts[b] = att
        cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--batch", str(b)] + (["--dev"] if DEV else [])
        rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc != 0:
            print(f"  batch {b + 1}/{nb}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"batch {b} failed 3 times (resumable: rerun the script)")
    print(f"  batch {b + 1}/{nb} done, {(time.time() - t0) / 60:.1f} min", flush=True)
RET = np.zeros((len(GRID), N_PAT, N_EP)); PB = np.zeros_like(RET); EN = np.zeros_like(RET); SM = np.zeros_like(RET)
CL = np.zeros_like(RET); FL = np.zeros_like(RET)
for b in range(nb):
    z = np.load(OUT / f"batch_{b:03d}.npz")
    for i, (s, p, e) in enumerate(z["jobs"]):
        RET[s, p, e], PB[s, p, e], EN[s, p, e], SM[s, p, e] = z["ret"][i], z["pb"][i], z["en"][i], z["sm"][i]
        CL[s, p, e], FL[s, p, e] = z["clip"][i], z["failed"][i]
retries = {int(b): a for b, a in attempts.items() if a > 1}
score = RET.mean(2).mean(1); energy = EN.mean((1, 2))
rows = []
for s, g in enumerate(GRID):
    pm = RET[s].mean(1)
    rows.append({"setting": s, "controller": g["controller"], "params": json.dumps({k: v for k, v in g.items() if k != "controller"}),
                 "score_mean_return": score[s], "se_over_patients": pm.std(ddof=1) / np.sqrt(N_PAT) if N_PAT > 1 else 0.0,
                 "mean_pb": PB[s].mean(), "mean_energy": energy[s], "mean_abs_action_change": SM[s].mean(),
                 "clip_events": int(CL[s].sum()), "failed_episodes": int(FL[s].sum())})
chosen = {}
for c in ("continuous", "single", "dual", "pi"):
    idx = [s for s, g in enumerate(GRID) if g["controller"] == c]
    if not idx:
        continue
    best = max(score[idx]); cand = [s for s in idx if score[s] >= best - 1e-9]
    s = min(cand, key=lambda i: energy[i]); chosen[c] = {"setting": int(s), **GRID[s], "score_mean_return": float(score[s]),
                                                       "mean_energy": float(energy[s]), "mean_pb": float(PB[s].mean())}
    for r_ in rows:
        r_["chosen"] = r_.get("chosen", False) or r_["setting"] == s
T_ = R / "results/phase5/tables"; T_.mkdir(parents=True, exist_ok=True)
with open(T_ / "baseline_tuning.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
prov = pv.provenance_record("configs/phase1_sim.yaml", seed=9_700_000, params={}, extra={"step": "5.3"}, require_clean=not DEV)
cfg = {"signal": "s = mean of last 4 normalized beta values (400 ms); thresholds = percentiles of the patient's smoothed "
                 "no-stimulation calibration series", "action_units": "fraction of A_max = 300 uA/cm2, 130 Hz",
       "selection": "highest mean dev return (lambda 0.5, mu 0.1; 50 dev patients x 3 x 30 s); ties -> lower energy",
       "controllers": chosen, "created_by": "scripts/p5_3_baselines.py"}
if not DEV:
    (R / "configs/phase5_baselines.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
n_fail = int(FL.sum()); all_ran = bool(np.all(RET != 0) or DEV)
PASS = n_fail == 0 and len(chosen) == 4 and all_ran
pv.write_json(R / "results/phase5/metrics/baseline_tuning.json", {"n_settings": len(GRID), "n_patients": N_PAT,
              "batch_size": MAXB, "batch_retries": retries,
              "episodes_per_patient": N_EP, "episode_steps": T, "failed_episodes": n_fail, "chosen": chosen,
              "PASS": PASS, "provenance": prov})
print(f"{len(GRID)} settings x {N_PAT} dev patients x {N_EP} episodes x {T / 10:g} s; failed episodes {n_fail}; "
      f"batches needing a retry: {retries or 'none'}")
for c, v in chosen.items():
    print(f"  {c:<11} chosen {json.dumps({k: v[k] for k in v if k not in ('setting', 'controller', 'score_mean_return', 'mean_energy', 'mean_pb')})}: "
          f"mean return {v['score_mean_return']:.2f}, mean Pb {v['mean_pb']:.3f}, energy {v['mean_energy']:.3f}")
print("STEP 5.3 PASS" if PASS else "STEP 5.3 FAIL")
