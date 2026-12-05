"""Step 5.3, round 3 (step 5.4 diagnosis, plan check 4 "grid range"): extend the THRESHOLD ranges of the adaptive
controllers downward, because after rounds 1 + 2 all three adaptive controllers sit at the lowest threshold tested
(single p_hi 50, dual (25, 50), PI target 50), so the search did not bracket their optima.
Round-2 rule kept below for reference; round 3 is defined by GRID3 (CHANGE_LOG, written after seeing 5.4 and its
diagnosis, before this runs; conservative for H2 because it can only strengthen the baselines):
  single  p_hi in {10, 20, 30, 40} x A_on in {0.15, 0.2, 0.25}                                        (12)
  dual    (p_lo, p_hi) in {(5,15), (10,25), (15,35), (25,40)} x rho {0.05, 0.1, 0.2} x cap {0.15, 0.25} (24)
  PI      target p_hi in {10, 25, 40} x Kp {0.5, 1, 2} x Ki {0.5, 2} x cap {0.15, 0.25}             (36)
  Same patients, network seeds, episodes; episode seeds 9,820,000 + batch; selection over rounds 1 + 2 + 3. No further
  round: an optimum again at a new lowest threshold is recorded as such.
Round 2 description:

Rule (CHANGE_LOG, written after seeing round 1 and before this runs; the direction is conservative for H2, because
it can only make the classical baselines stronger): every controller's amplitude dimension is extended to the same
low values, so all four are tuned symmetrically:
  continuous A in {0.05, 0.1, 0.15, 0.2}                                                          (4)
  single     p_hi in {50, 60, 70, 75, 80} x A_on in {0.1, 0.25}                                   (10)
  dual       the 15 round-1 (p_lo, p_hi, rho) settings x amplitude ceiling cap in {0.1, 0.25}     (30)
  PI         the 12 round-1 (p_hi, Kp, Ki) settings x cap in {0.1, 0.25}                          (24)
Same patients, 3 episodes x 30 s, network seeds 9,700,000 + 3*patient + episode (identical to round 1), batches of 512
in their own subprocesses, episode seeds 9,810,000 + batch. Selection rule unchanged, over rounds 1 + 2 together.
No further round: if the continuous optimum is again at the lowest value (0.05 = 15 uA/cm2), that is recorded as the
result ("optimum at the lowest tested amplitude").
Outputs: results/phase5/tables/baseline_tuning.csv (rounds 1 + 2; round 1 alone kept as baseline_tuning_round1.csv),
         configs/phase5_baselines.yaml, results/phase5/metrics/baseline_tuning.json, results/phase5/figures/continuous_amplitude.{pdf,png}
"""
import csv
import json
import os
import pathlib
import shutil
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
DUAL = [(lo, hi, r) for lo, hi in ((25, 50), (40, 60), (50, 75), (60, 80), (50, 90)) for r in (0.05, 0.1, 0.2)]
PIS = [(p, kp, ki) for p in (50, 75) for kp in (0.5, 1.0, 2.0) for ki in (0.5, 2.0)]
GRID1 = ([{"controller": "continuous", "A": A} for A in (0.25, 0.5, 0.75, 1.0)]
         + [{"controller": "single", "p_hi": p, "A": A} for p in (50, 60, 70, 75, 80) for A in (0.5, 0.75, 1.0)]
         + [{"controller": "dual", "p_lo": lo, "p_hi": hi, "rho": r} for lo, hi, r in DUAL]
         + [{"controller": "pi", "p_hi": p, "kp": kp, "ki": ki} for p, kp, ki in PIS])
GRID3 = ([{"controller": "single", "p_hi": p, "A": A} for p in (10, 20, 30, 40) for A in (0.15, 0.2, 0.25)]
         + [{"controller": "dual", "p_lo": lo, "p_hi": hi, "rho": r, "cap": c} for lo, hi in ((5, 15), (10, 25), (15, 35), (25, 40))
            for r in (0.05, 0.1, 0.2) for c in (0.15, 0.25)]
         + [{"controller": "pi", "p_hi": p, "kp": kp, "ki": ki, "cap": c} for p in (10, 25, 40) for kp in (0.5, 1.0, 2.0)
            for ki in (0.5, 2.0) for c in (0.15, 0.25)])
GRID2 = ([{"controller": "continuous", "A": A} for A in (0.05, 0.1, 0.15, 0.2)]
         + [{"controller": "single", "p_hi": p, "A": A} for p in (50, 60, 70, 75, 80) for A in (0.1, 0.25)]
         + [{"controller": "dual", "p_lo": lo, "p_hi": hi, "rho": r, "cap": c} for lo, hi, r in DUAL for c in (0.1, 0.25)]
         + [{"controller": "pi", "p_hi": p, "kp": kp, "ki": ki, "cap": c} for p, kp, ki in PIS for c in (0.1, 0.25)])
N_PAT, N_EP, T, MAXB = (2, 1, 3, 5) if DEV else (50, 3, 300, 512)
KW = dict(burn_s=0.1, calib_s=0.4) if DEV else {}
if DEV:
    GRID1, GRID2, GRID3 = GRID1[::9], GRID2[::17], GRID3[::18]
dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); th = D["theta_off"][:N_PAT].astype(np.float32)
OUT = pathlib.Path("/tmp/p5_3_dev") if DEV else R / "data/p5_baselines"; OUT.mkdir(parents=True, exist_ok=True)
J1 = [(s, p, e) for s in range(len(GRID1)) for p in range(N_PAT) for e in range(N_EP)]
J2 = [(s, p, e) for s in range(len(GRID2)) for p in range(N_PAT) for e in range(N_EP)]
J3 = [(s, p, e) for s in range(len(GRID3)) for p in range(N_PAT) for e in range(N_EP)]
nb1, nb2, nb3 = (int(np.ceil(len(j) / MAXB)) for j in (J1, J2, J3))


def run_batch(b):
    J = J3[b * MAXB:(b + 1) * MAXB]; n_real = len(J); J = J + [J[i % n_real] for i in range(MAXB - n_real)]; B = len(J)
    be = SpikingBackend(); be.set_network_seeds([9_700_000 + 3 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, th[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, **KW)
    env.reset(9_820_000 + b)
    bank = BaselineBank([GRID3[s] for s, _, _ in J]); bank.reset(env)
    ret = np.zeros(B); pb = np.zeros(B); en = np.zeros(B); sm = np.zeros(B)
    for k in range(T):
        o, r, te, tr, inf = env.step(bank.act(env))
        ret += r; pb += np.nan_to_num(inf["pb"]); en += inf["energy"]; sm += -inf["terms"]["smooth"] / 0.1
    np.savez(OUT / f"r3_batch_{b:03d}.npz", jobs=np.array(J[:n_real]), ret=ret[:n_real], pb=pb[:n_real] / T,
             en=en[:n_real] / T, sm=sm[:n_real] / T, clip=env.clip_count[:n_real], failed=env.failed[:n_real])


if PART:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
assert all((OUT / f"batch_{b:03d}.npz").exists() for b in range(nb1)), "round 1 must be complete"
assert all((OUT / f"ext_batch_{b:03d}.npz").exists() for b in range(nb2)), "round 2 must be complete"
t0 = time.time(); attempts = {}
for b in range(nb3):
    f = OUT / f"r3_batch_{b:03d}.npz"
    for att in (1, 2, 3):
        if f.exists():
            break
        attempts[b] = att
        cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--batch", str(b)] + (["--dev"] if DEV else [])
        rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc != 0:
            print(f"  batch {b + 1}/{nb3}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"batch {b} failed 3 times (resumable: rerun the script)")
    print(f"  batch {b + 1}/{nb3} done, {(time.time() - t0) / 60:.1f} min", flush=True)

GRID = GRID1 + GRID2 + GRID3; n1 = len(GRID1); n2 = n1 + len(GRID2)
RET = np.zeros((len(GRID), N_PAT, N_EP)); PB = np.zeros_like(RET); EN = np.zeros_like(RET); SM = np.zeros_like(RET)
CL = np.zeros_like(RET); FL = np.zeros_like(RET)
for files, off in (([OUT / f"batch_{b:03d}.npz" for b in range(nb1)], 0), ([OUT / f"ext_batch_{b:03d}.npz" for b in range(nb2)], n1),
                   ([OUT / f"r3_batch_{b:03d}.npz" for b in range(nb3)], n2)):
    for f in files:
        z = np.load(f)
        for i, (s, p, e) in enumerate(z["jobs"]):
            s = s + off
            RET[s, p, e], PB[s, p, e], EN[s, p, e], SM[s, p, e] = z["ret"][i], z["pb"][i], z["en"][i], z["sm"][i]
            CL[s, p, e], FL[s, p, e] = z["clip"][i], z["failed"][i]
score = RET.mean(2).mean(1); energy = EN.mean((1, 2))
rows = []
for s, g in enumerate(GRID):
    pm = RET[s].mean(1)
    rows.append({"setting": s, "round": 1 if s < n1 else (2 if s < n2 else 3), "controller": g["controller"],
                 "params": json.dumps({k: v for k, v in g.items() if k != "controller"}), "score_mean_return": score[s],
                 "se_over_patients": pm.std(ddof=1) / np.sqrt(N_PAT) if N_PAT > 1 else 0.0, "mean_pb": PB[s].mean(),
                 "mean_energy": energy[s], "mean_abs_action_change": SM[s].mean(), "clip_events": int(CL[s].sum()),
                 "failed_episodes": int(FL[s].sum()), "chosen": False})
chosen = {}
for c in ("continuous", "single", "dual", "pi"):
    idx = [s for s, g in enumerate(GRID) if g["controller"] == c]
    best = max(score[idx]); cand = [s for s in idx if score[s] >= best - 1e-9]
    s = min(cand, key=lambda i: energy[i]); rows[s]["chosen"] = True
    chosen[c] = {"setting": int(s), "round": 1 if s < n1 else (2 if s < n2 else 3), **GRID[s], "score_mean_return": float(score[s]),
                 "mean_energy": float(energy[s]), "mean_pb": float(PB[s].mean())}
T_ = R / "results/phase5/tables"
if not DEV and not (T_ / "baseline_tuning_rounds12.csv").exists():
    shutil.copy(T_ / "baseline_tuning.csv", T_ / "baseline_tuning_rounds12.csv")
with open(T_ / "baseline_tuning.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
cont = sorted([(GRID[s]["A"], score[s], PB[s].mean(), energy[s]) for s in range(len(GRID)) if GRID[s]["controller"] == "continuous"])
at_edge = chosen["continuous"]["A"] == min(a for a, *_ in cont)
prov = pv.provenance_record("configs/phase1_sim.yaml", seed=9_700_000, params={}, extra={"step": "5.3 round 3"}, require_clean=not DEV)
cfg = {"signal": "s = mean of last 4 normalized beta values (400 ms); thresholds = percentiles of the patient's smoothed "
                 "no-stimulation calibration series", "action_units": "fraction of A_max = 300 uA/cm2, 130 Hz",
       "selection": "highest mean dev return (lambda 0.5, mu 0.1; 50 dev patients x 3 x 30 s) over rounds 1 + 2 + 3; "
                    "ties -> lower energy", "controllers": chosen, "continuous_optimum_at_lowest_tested_amplitude": bool(at_edge),
       "created_by": "scripts/p5_3_baselines.py (1), p5_3b_baselines_ext.py (2), p5_3c_baselines_r3.py (3)"}
if not DEV:
    (R / "configs/phase5_baselines.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
n_fail = int(FL.sum()); retries = {int(b): a for b, a in attempts.items() if a > 1}
PASS = n_fail == 0 and len(chosen) == 4
pv.write_json(R / "results/phase5/metrics/baseline_tuning.json", {"n_settings": len(GRID), "round1": n1, "round2": len(GRID2), "round3": len(GRID3),
              "n_patients": N_PAT, "episodes_per_patient": N_EP, "episode_steps": T, "failed_episodes": n_fail,
              "batch_retries_round3": retries, "chosen": chosen, "continuous_amplitude_curve": cont,
              "continuous_optimum_at_lowest_tested_amplitude": bool(at_edge), "PASS": PASS, "provenance": prov})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
A = np.array([c[0] for c in cont]) * 300
fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.plot(A, [c[2] for c in cont], "o-", color="#2171b5", ms=3, lw=1.2, label="Normalized beta (mean)")
ax.plot(A, [c[3] for c in cont], "s--", color="#999999", ms=3, lw=1.0, label="Normalized energy (mean)")
ax.set_xlabel("Continuous 130 Hz amplitude (uA/cm$^2$)"); ax.set_ylabel("Mean over dev patients")
ax.axvline(chosen["continuous"]["A"] * 300, color="#c0392b", lw=0.9, ls=":")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22))
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase5/figures/continuous_amplitude.{ext}")
print(f"rounds 1 + 2 + 3: {len(GRID)} settings x {N_PAT} dev patients x {N_EP} episodes; failed episodes {n_fail}; retries {retries or 'none'}")
print("continuous amplitude curve (A fraction: mean return, mean Pb, energy): " +
      "; ".join(f"{a:.2f}: {r:.1f}, {p:.3f}, {e:.3f}" for a, r, p, e in cont))
for c, v in chosen.items():
    print(f"  {c:<11} chosen (round {v['round']}) {json.dumps({k: v[k] for k in v if k not in ('setting', 'round', 'controller', 'score_mean_return', 'mean_energy', 'mean_pb')})}: "
          f"mean return {v['score_mean_return']:.2f}, mean Pb {v['mean_pb']:.3f}, energy {v['mean_energy']:.3f}")
print(f"continuous optimum at the lowest tested amplitude: {at_edge}")
for c in ("single", "dual", "pi"):
    lo = min(g["p_hi"] for g in GRID if g["controller"] == c)
    print(f"  {c}: chosen threshold p_hi {chosen[c]['p_hi']} (lowest tested {lo}; at edge: {chosen[c]['p_hi'] == lo})")
print("STEP 5.3 PASS" if PASS else "STEP 5.3 FAIL")
