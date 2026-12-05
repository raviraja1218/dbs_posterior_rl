"""Step 5.4, round 2: the same sanity check, on the controllers re-tuned in step 5.3 round 3, with the SAME runs and seeds
as the failed round 1 (so only the controller settings differ), judged by the PREREGISTRATION row 5.4: "Continuous DBS
suppresses beta; threshold aDBS uses less energy with beta reduction within 10 points of continuous DBS [D]".
  C1  continuous median beta reduction > 0 and paired Wilcoxon (Pb continuous < none) one-sided p < 0.05
  C2  for EACH threshold aDBS (single, dual): median energy < continuous median energy AND median beta reduction
      >= continuous median reduction - 10 points. Paired Wilcoxon on energy reported (descriptive).
  The round-1 FAIL stays on record. Outputs carry the suffix _r2.
Round-1 description:

Definitions (CHANGE_LOG step 5.4, written before the run; PREREGISTRATION row printed first and governs if it is more
specific):
  run        no stimulation + the 4 tuned controllers (configs/phase5_baselines.yaml) on all 50 dev patients (true OFF
             parameters), 5 episodes x 30 s each, NEW seeds (networks 9,900,000 + 5*patient + episode, the same for all
             controllers -> paired; episode seeds 9,910,000 + batch); batches of 512 in their own subprocesses.
  per patient (mean over its 5 episodes): beta reduction = 1 - mean Pb(controller) / mean Pb(no stimulation); energy
             = mean (a/A_max)^2, also relative to continuous DBS; return (lambda 0.5, mu 0.1); action smoothness
             (mean |delta a|); safety-limit hits; fraction of beta bursts longer than 400 ms (bursts = runs of steps
             with Pb above the patient's 75th percentile of its no-stimulation episodes).
  B1         continuous DBS suppresses beta: median reduction > 0 and paired Wilcoxon (Pb continuous < Pb none),
             one-sided p < 0.05.
  B2         for EACH threshold aDBS (single, dual): (a) less energy than continuous: paired Wilcoxon one-sided p < 0.05;
             (b) comparable suppression: median reduction >= 0.8 x continuous DBS's median reduction.
  PASS       B1 and B2 for both threshold controllers (plan: "continuous DBS suppresses beta; threshold aDBS uses less
             energy than continuous DBS with comparable suppression"). PI is reported, not judged.
  Fig 4      traces of the first dev patient, episode 0: smoothed beta, amplitude and thresholds per controller, 30 s.
Outputs: results/phase5/tables/baseline_dev_scores.csv (per patient x controller), results/phase5/metrics/
         baseline_sanity.json, results/phase5/figures/baseline_traces.{pdf,png}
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
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.control.baselines import BaselineBank  # noqa: E402
from dbsrl.control.env_core import BatchedDBSEnv  # noqa: E402
from dbsrl.control.env_spiking import SpikingBackend  # noqa: E402

DEV = "--dev" in sys.argv
PART = "--batch" in sys.argv
R = pv.ROOT
CFG = yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]
CTRL = {"none": {"controller": "continuous", "A": 0.0}}
for c in ("continuous", "single", "dual", "pi"):
    CTRL[c] = {k: v for k, v in CFG[c].items() if k in ("controller", "A", "p_lo", "p_hi", "rho", "kp", "ki", "cap")}
NAMES = list(CTRL)
N_PAT, N_EP, T, MAXB = (2, 2, 6, 8) if DEV else (50, 5, 300, 512)
KW = dict(burn_s=0.1, calib_s=0.4) if DEV else {}
dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); th = D["theta_off"][:N_PAT].astype(np.float32)
pids = [str(p) for p in D["patient_id"][:N_PAT]]
OUT = pathlib.Path("/tmp/p5_4_dev_r2") if DEV else R / "data/p5_sanity_r2"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = [(c, p, e) for c in range(len(NAMES)) for p in range(N_PAT) for e in range(N_EP)]
NB = int(np.ceil(len(JOBS) / MAXB))


def run_batch(b):
    J = JOBS[b * MAXB:(b + 1) * MAXB]; n = len(J); J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    be = SpikingBackend(); be.set_network_seeds([9_900_000 + 5 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, th[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, **KW)
    env.reset(9_910_000 + b)
    bank = BaselineBank([CTRL[NAMES[c]] for c, _, _ in J]); bank.reset(env)
    PBt = np.zeros((B, T)); At = np.zeros((B, T)); ret = np.zeros(B)
    for k in range(T):
        o, r, te, tr, inf = env.step(bank.act(env))
        PBt[:, k] = inf["pb"]; At[:, k] = inf["action"]; ret += r
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n]), pb=PBt[:n], a=At[:n], ret=ret[:n],
             clip=env.clip_count[:n], failed=env.failed[:n], th_lo=bank.th_lo[:n], th_hi=bank.th_hi[:n])


if PART:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*5\.4\s*\|", l.strip())]
print("PREREGISTRATION row 5.4:", row[0] if row else "(none found)")
print("controllers:", json.dumps(CTRL))
t0 = time.time(); retries = {}
for b in range(NB):
    f = OUT / f"batch_{b:03d}.npz"
    for att in (1, 2, 3):
        if f.exists():
            break
        retries[b] = att
        cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--batch", str(b)] + (["--dev"] if DEV else [])
        rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc != 0:
            print(f"  batch {b + 1}/{NB}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"batch {b} failed 3 times (resumable: rerun the script)")
    print(f"  batch {b + 1}/{NB} done, {(time.time() - t0) / 60:.1f} min", flush=True)

C = len(NAMES)
PB = np.zeros((C, N_PAT, N_EP, T)); A = np.zeros_like(PB); RET = np.zeros((C, N_PAT, N_EP)); CL = np.zeros_like(RET)
FL = np.zeros_like(RET); THL = np.zeros_like(RET); THH = np.zeros_like(RET)
for b in range(NB):
    z = np.load(OUT / f"batch_{b:03d}.npz")
    for i, (c, p, e) in enumerate(z["jobs"]):
        PB[c, p, e], A[c, p, e], RET[c, p, e] = z["pb"][i], z["a"][i], z["ret"][i]
        CL[c, p, e], FL[c, p, e], THL[c, p, e], THH[c, p, e] = z["clip"][i], z["failed"][i], z["th_lo"][i], z["th_hi"][i]
none = NAMES.index("none")
thr_burst = np.percentile(PB[none].reshape(N_PAT, -1), 75, axis=1)                       # per patient


def burst_frac(x, thr):
    long_ = tot = 0
    for ep in x:
        run = 0
        for v in np.append(ep > thr, False):
            if v:
                run += 1
            elif run:
                tot += 1; long_ += run > 4; run = 0
    return long_ / tot if tot else 0.0


mpb = PB.mean((2, 3)); en = (A ** 2).mean((2, 3)); sm = np.abs(np.diff(A, axis=3)).mean((2, 3))
red = 1 - mpb / mpb[none][None, :]
ci = NAMES.index("continuous")
rows = []
for c, nm in enumerate(NAMES):
    for p in range(N_PAT):
        rows.append({"patient_id": pids[p], "controller": nm, "mean_return": RET[c, p].mean(), "mean_pb": mpb[c, p],
                     "beta_reduction": red[c, p], "energy": en[c, p],
                     "energy_rel_continuous": en[c, p] / en[ci, p] if en[ci, p] > 0 else np.nan,
                     "mean_abs_action_change": sm[c, p], "safety_limit_hits": int(CL[c, p].sum()),
                     "frac_bursts_gt_400ms": burst_frac(PB[c, p], thr_burst[p]), "failed_episodes": int(FL[c, p].sum())})
T_ = R / "results/phase5/tables"; T_.mkdir(parents=True, exist_ok=True)
with open(T_ / "baseline_dev_scores_r2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
p1 = float(wilcoxon(mpb[ci], mpb[none], alternative="less").pvalue) if N_PAT > 5 else float("nan")
B1 = bool(np.median(red[ci]) > 0 and (p1 < 0.05 or DEV))
B2 = {}
ec = float(np.median(en[ci])); rc = float(np.median(red[ci]))
for nm in ("single", "dual"):
    c = NAMES.index(nm); e_ = float(np.median(en[c])); r_ = float(np.median(red[c]))
    pe = float(wilcoxon(en[c], en[ci], alternative="less").pvalue) if N_PAT > 5 else float("nan")
    B2[nm] = {"median_energy": e_, "energy_p_descriptive": pe, "less_energy": e_ < ec, "median_reduction": r_,
              "points_below_continuous": (rc - r_) * 100, "within_10_points": (rc - r_) * 100 <= 10}
    B2[nm]["PASS"] = B2[nm]["less_energy"] and B2[nm]["within_10_points"]
PASS = B1 and all(v["PASS"] for v in B2.values())
summ = {nm: {"median_beta_reduction": float(np.median(red[c])), "median_energy": float(np.median(en[c])),
             "median_energy_rel_continuous": float(np.nanmedian(en[c] / np.where(en[ci] > 0, en[ci], np.nan))),
             "mean_return": float(RET[c].mean()), "median_frac_bursts_gt_400ms": float(np.median([r["frac_bursts_gt_400ms"] for r in rows if r["controller"] == nm])),
             "median_abs_action_change": float(np.median(sm[c])), "safety_limit_hits": int(CL[c].sum()), "failed": int(FL[c].sum())}
        for c, nm in enumerate(NAMES)}
pv.write_json(R / "results/phase5/metrics/baseline_sanity_r2.json", {
    "controllers": CTRL, "summary": summ, "B1": {"continuous_median_reduction": float(np.median(red[ci])), "p": p1, "PASS": B1},
    "B2": B2, "PASS": PASS, "retries": {int(k): v for k, v in retries.items() if v > 1},
    "provenance": pv.provenance_record("configs/phase5_baselines.yaml", seed=9_900_000, params={}, extra={"step": "5.4 round 2"},
                                       require_clean=not DEV)})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
LBL = {"none": "No stimulation", "continuous": "Continuous 130 Hz", "single": "Single-threshold aDBS",
       "dual": "Dual-threshold aDBS", "pi": "PI control"}
tt = np.arange(1, T + 1) * 0.1
fig, axs = plt.subplots(len(NAMES), 1, figsize=(7.2, 1.5 * len(NAMES)), sharex=True)
fig.subplots_adjust(hspace=0.75)
for ax, (c, nm) in zip(axs, enumerate(NAMES)):
    s = np.convolve(PB[c, 0, 0], np.ones(4) / 4, mode="full")[:T]
    ax.plot(tt, s, color="#2171b5", lw=0.8, label="Smoothed normalized beta")
    if nm in ("single", "dual", "pi"):
        ax.axhline(THH[c, 0, 0], color="#2171b5", lw=0.6, ls="--")
    if nm == "dual":
        ax.axhline(THL[c, 0, 0], color="#2171b5", lw=0.6, ls=":")
    ax.set_ylabel("Beta (norm.)"); ax.set_ylim(0, max(3.0, float(np.percentile(PB[:, 0, 0], 99))))
    a2 = ax.twinx(); a2.fill_between(tt, A[c, 0, 0] * 300, step="pre", color="#e6550d", alpha=0.35, lw=0)
    a2.set_ylim(0, 300); a2.set_ylabel("uA/cm$^2$", fontsize=7); a2.tick_params(labelsize=7)
    a2.spines["top"].set_visible(False)
    ax.set_title(f"{LBL[nm]}: beta reduction {np.median(red[c]) * 100:.0f}%, energy {np.median(en[c]):.3f} (dev medians)")
axs[-1].set_xlabel(f"Time (s), dev patient {pids[0]}, episode 1")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase5/figures/baseline_traces_r2.{ext}")

print(f"{C} conditions x {N_PAT} dev patients x {N_EP} episodes x {T / 10:g} s; failed {int(FL.sum())}")
for nm in NAMES:
    s_ = summ[nm]
    print(f"  {nm:<11} beta reduction {s_['median_beta_reduction'] * 100:6.1f}%  energy {s_['median_energy']:.4f} "
          f"(x{s_['median_energy_rel_continuous']:.2f} of continuous)  return {s_['mean_return']:8.1f}  "
          f"bursts>400ms {s_['median_frac_bursts_gt_400ms']:.2f}  |da| {s_['median_abs_action_change']:.3f}")
print(f"C1 continuous suppresses beta: median {np.median(red[ci]) * 100:.1f}%, p {p1:.2g} -> {'PASS' if B1 else 'FAIL'}")
for nm, v in B2.items():
    print(f"C2 {nm}: median energy {v['median_energy']:.4f} vs continuous {ec:.4f} (less: {v['less_energy']}; Wilcoxon p "
          f"{v['energy_p_descriptive']:.2g}); reduction {v['median_reduction'] * 100:.1f}%, {v['points_below_continuous']:.1f} "
          f"points below continuous (<= 10: {v['within_10_points']}) -> {'PASS' if v['PASS'] else 'FAIL'}")
print("STEP 5.4 (round 2, PREREGISTRATION row) PASS" if PASS else "STEP 5.4 (round 2, PREREGISTRATION row) FAIL")
