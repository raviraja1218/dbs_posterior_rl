"""Step 6.5: select the final checkpoints (dev data only) and score every policy and baseline on NEW dev episodes.

Definitions (CHANGE_LOG, written before the run; PREREGISTRATION Sec. 6 printed first and governs):
  selection  nominal, prior_rand, post_cond: per seed the checkpoint with the highest mean return over the 50 dev
             patients x 5 episodes (the evaluations logged in training, data/p6_runs/<policy>/seed<k>/evals.json).
             post_rand (one policy per patient): per patient and seed the checkpoint with the highest return on its own
             patient (10 x 30 s, logged in training). The chosen actor is copied to .../final.pt (frozen).
  dev scores NEW seeds (networks 40,000,000 + 5 x patient + episode, the same for every controller -> paired by
             network; episode seeds 40,100,000 + batch): 50 dev patients x 5 episodes x 30 s, true OFF parameters; no
             stimulation, the 4 tuned baselines (configs/phase5_baselines.yaml), nominal / prior_rand / post_cond (3 seeds;
             post_cond receives the patient's 20-number OFF summary), post_rand (3 seeds, its 10 patients only).
             Batches of <= 512 in their own subprocesses.
  metrics    per patient (mean of its 5 episodes; for a policy also the mean over its 3 seeds, the PREREGISTRATION unit of
             analysis): return; beta reduction = 1 - mean Pb / mean Pb(no stimulation); energy = mean a^2 and relative to
             continuous DBS; smoothness = mean |delta a|; safety-limit hits; fraction of beta bursts longer than 400 ms
             (runs of steps with Pb above the patient's 75th percentile under no stimulation; Phase 5 definition).
  Phase 7    posterior-randomised per-patient budget by the plan's rule: the transitions at which the mean curve of the 10
             dev patients first comes within 5 % of its final return (95 % of the final return), per seed, largest over
             seeds; cost = 150 test patients x 3 seeds x that budget at the measured rate.
  target     (plan) one frozen checkpoint per policy and seed; the dev scores table complete. Dev comparisons are
             descriptive; hypothesis tests are Phase 7 on test patients.
Outputs: results/phase6/models/*/.../final.pt, tables/checkpoint_selection.csv, tables/dev_scores_all.csv,
metrics/dev_scores.json, figures/dev_scores.{pdf,png}."""
import csv
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT
SEEDS = [2000] if DEV else [2000, 2001, 2002]
N_PAT, N_EP, T, MAXB, NPR = (2, 1, 5, 8, 2) if DEV else (50, 5, 300, 512, 10)
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
RUNS = R / ("tmp_dev_p6" if DEV else "data/p6_runs")
MOD = R / "results/phase6/models"
OUT = pathlib.Path("/tmp/p6_5_dev") if DEV else R / "data/p6_dev_scores"; OUT.mkdir(parents=True, exist_ok=True)
CFG = yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]
BASE = {"none": {"controller": "continuous", "A": 0.0}}
for c in ("continuous", "single", "dual", "pi"):
    BASE[c] = {k: v for k, v in CFG[c].items() if k in ("controller", "A", "p_lo", "p_hi", "rho", "kp", "ki", "cap")}
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); PIDS = [str(p) for p in D["patient_id"][:N_PAT]]
TH = D["theta_off"][:N_PAT].astype(np.float32)
Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
SUMM = np.stack([Z["vectors"][keys.index(f"{p}_OFF")] for p in PIDS]).astype(np.float32)
# controllers: (name, seed) ; seed None for baselines
CTRL = [(b, None) for b in BASE] + [(p, s) for p in ("nominal", "prior_rand", "post_cond", "post_rand") for s in SEEDS]
JOBS = [(c, p, e) for c, (nm, _) in enumerate(CTRL) for p in range(N_PAT) for e in range(N_EP) if nm != "post_rand" or p < NPR]
NB = int(np.ceil(len(JOBS) / MAXB))


def final_path(nm, s, pid=None):
    return MOD / nm / f"seed{s}" / (pid if nm == "post_rand" else "") / "final.pt"


def run_batch(b):
    import torch
    import torch.nn as nn
    from dbsrl.control.baselines import BaselineBank
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp
    J = JOBS[b * MAXB:(b + 1) * MAXB]; n = len(J); J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds([40_000_000 + 5 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, TH[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1,
                        context=SUMM[[p for _, p, _ in J]], **KW)
    o, _ = env.reset(40_100_000 + b)
    bank = BaselineBank([BASE[CTRL[c][0]] if CTRL[c][1] is None else BASE["none"] for c, _, _ in J]); bank.reset(env)
    groups = {}                                                   # actor file -> (env indices, input width)
    for i, (c, p, _) in enumerate(J):
        nm, s = CTRL[c]
        if s is not None:
            f = final_path(nm, s, PIDS[p]); groups.setdefault(str(f), [[], 33 if nm == "post_cond" else 13])[0].append(i)
    actors = {}
    for f, (idx, w) in groups.items():
        ck = torch.load(f, map_location="cpu", weights_only=False)
        a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
        assert ck["obs_dim"] == w; actors[f] = (a, np.array(idx), w)
    PBt = np.zeros((B, T)); At = np.zeros((B, T)); ret = np.zeros(B)
    for k in range(T):
        act = bank.act(env)
        with torch.no_grad():
            for a, idx, w in actors.values():
                act[idx] = (a(torch.as_tensor(o[idx, :w])).numpy()[:, 0] + 1) / 2
        o, r, te, tr, inf = env.step(act)
        PBt[:, k] = inf["pb"]; At[:, k] = inf["action"]; ret += r
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n]), pb=PBt[:n], a=At[:n], ret=ret[:n],
             clip=env.clip_count[:n], failed=env.failed[:n])


if "--batch" in sys.argv:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
txt = (R / "PREREGISTRATION.md").read_text()
lines, keep = txt.splitlines(), []
for ln in lines:
    num = re.match(r"^#+\s*(?:Sec(?:tion)?\.?\s*)?(\d+)", ln)
    if num:
        if keep and int(num.group(1)) != 6:
            break
        if int(num.group(1)) == 6:
            keep.append(ln); continue
    if keep:
        keep.append(ln)
print("PREREGISTRATION Sec. 6:\n" + ("\n".join(keep).strip() if keep else "(section heading not found; see PREREGISTRATION.md)") + "\n",
      flush=True)

# ---------------- selection (dev data only)
sel = []
for nm in ("nominal", "prior_rand", "post_cond"):
    for s in SEEDS:
        ev = json.loads((RUNS / nm / f"seed{s}" / "evals.json").read_text())
        best = max(ev, key=lambda e: e["mean"])
        src = MOD / nm / f"seed{s}" / f"ckpt_{best['transitions']:08d}.pt"; shutil.copy(src, final_path(nm, s))
        sel.append({"policy": nm, "seed": s, "patient_id": "", "checkpoint_transitions": best["transitions"],
                    "selection_return": best["mean"], "n_checkpoints": len(ev), "sha256": pv.sha256(final_path(nm, s))})
for s in SEEDS:
    ev = json.loads((RUNS / "post_rand" / f"seed{s}" / "evals.json").read_text())
    for k, pid in enumerate(PIDS[:NPR]):
        j = int(np.argmax([e["per_patient"][k] for e in ev]))
        src = MOD / "post_rand" / f"seed{s}" / pid / f"ckpt_{ev[j]['transitions']:08d}.pt"; shutil.copy(src, final_path("post_rand", s, pid))
        sel.append({"policy": "post_rand", "seed": s, "patient_id": pid, "checkpoint_transitions": ev[j]["transitions"],
                    "selection_return": ev[j]["per_patient"][k], "n_checkpoints": len(ev),
                    "sha256": pv.sha256(final_path("post_rand", s, pid))})
T_ = R / "results/phase6/tables"; T_.mkdir(parents=True, exist_ok=True)
with open(T_ / "checkpoint_selection.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
for r in sel:
    if r["policy"] != "post_rand":
        print(f"  selected {r['policy']:<10} seed {r['seed']}: checkpoint {r['checkpoint_transitions']:,} (dev {r['selection_return']:.1f})")
print(f"  selected post_rand: {sum(r['policy'] == 'post_rand' for r in sel)} per-patient checkpoints", flush=True)

# ---------------- Phase 7 post_rand budget (plan rule) and cost
bud = {}
for s in SEEDS:
    ev = json.loads((RUNS / "post_rand" / f"seed{s}" / "evals.json").read_text())
    curve = [np.mean(e["per_patient"]) for e in ev]; fin = curve[-1]
    bud[s] = int(next(e["transitions"] for e, c in zip(ev, curve) if abs(c - fin) <= 0.05 * abs(fin)))
tp = json.loads((R / "results/phase6/metrics/train_post_rand.json").read_text())
rate = tp["phase7_cost_estimate"]["minutes_per_patient_per_seed"] / tp["budget_per_patient"]       # min per transition
B7 = max(bud.values()); cost_h = 150 * 3 * B7 * rate / 60
print(f"  post_rand Phase 7 budget (95 % of final return): per seed {bud} -> {B7:,} transitions; "
      f"cost 150 x 3 x {B7:,} = {cost_h:.0f} h", flush=True)

# ---------------- dev scores on new seeds
t0 = time.time()
for b in range(NB):
    f = OUT / f"batch_{b:03d}.npz"
    for att in (1, 2, 3):
        if f.exists():
            break
        rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--batch", str(b)]
                            + (["--dev"] if DEV else []), env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc:
            print(f"  batch {b + 1}/{NB}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"batch {b} failed 3 times (resumable: rerun)")
    print(f"  batch {b + 1}/{NB} done, {(time.time() - t0) / 60:.1f} min", flush=True)

C = len(CTRL)
PB = np.full((C, N_PAT, N_EP, T), np.nan); A = np.full_like(PB, np.nan); RET = np.full((C, N_PAT, N_EP), np.nan)
CL = np.zeros((C, N_PAT, N_EP)); FL = np.zeros_like(CL)
for b in range(NB):
    z = np.load(OUT / f"batch_{b:03d}.npz")
    for i, (c, p, e) in enumerate(z["jobs"]):
        PB[c, p, e], A[c, p, e], RET[c, p, e], CL[c, p, e], FL[c, p, e] = z["pb"][i], z["a"][i], z["ret"][i], z["clip"][i], z["failed"][i]
ni, ci = 0, 1
thr = np.nanpercentile(PB[ni].reshape(N_PAT, -1), 75, axis=1)


def burst_frac(x, t):
    long_ = tot = 0
    for ep in x:
        run = 0
        for v in np.append(ep > t, False):
            if v:
                run += 1
            elif run:
                tot += 1; long_ += run > 4; run = 0
    return long_ / tot if tot else 0.0


def metrics(c_list, p):
    """Patient p, averaged over the episodes of the given controller indices (several = seeds pooled)."""
    pb = np.nanmean([PB[c, p] for c in c_list]); a = np.stack([A[c, p] for c in c_list])
    en = float(np.mean(a ** 2)); enc = float(np.mean(A[ci, p] ** 2))
    return {"mean_return": float(np.nanmean([RET[c, p] for c in c_list])), "mean_pb": float(pb),
            "beta_reduction": float(1 - pb / np.nanmean(PB[ni, p])), "energy": en,
            "energy_rel_continuous": en / enc if enc > 0 else float("nan"),
            "mean_abs_action_change": float(np.abs(np.diff(a, axis=-1)).mean()),
            "safety_limit_hits": int(sum(CL[c, p].sum() for c in c_list)),
            "frac_bursts_gt_400ms": float(np.mean([burst_frac(PB[c, p], thr[p]) for c in c_list])),
            "failed_episodes": int(sum(FL[c, p].sum() for c in c_list))}


rows = []
for c, (nm, s) in enumerate(CTRL):
    for p in range(N_PAT):
        if not np.isnan(RET[c, p]).any():
            rows.append({"controller": nm, "seed": "" if s is None else s, "patient_id": PIDS[p], **metrics([c], p)})
for nm in ("nominal", "prior_rand", "post_cond", "post_rand"):
    cs = [c for c, (n_, s) in enumerate(CTRL) if n_ == nm]
    for p in range(NPR if nm == "post_rand" else N_PAT):
        rows.append({"controller": nm, "seed": "all", "patient_id": PIDS[p], **metrics(cs, p)})
with open(T_ / "dev_scores_all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

ORDER = ["none", "continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]
pooled = lambda nm: [r for r in rows if r["controller"] == nm and r["seed"] in ("", "all")]
summ = {}
print("\nDev scores (new seeds; per patient, policies pooled over 3 seeds; post_rand on its 10 patients):")
print(f"  {'controller':<11} {'return':>8} {'beta red.':>9} {'energy/cont':>11} {'|da|':>6} {'>400ms':>7} {'limit':>6} {'failed':>6}")
for nm in ORDER:
    rr = pooled(nm)
    s_ = {"n_patients": len(rr), "mean_return": float(np.mean([r["mean_return"] for r in rr])),
          "median_beta_reduction": float(np.median([r["beta_reduction"] for r in rr])),
          "median_energy_rel_continuous": float(np.nanmedian([r["energy_rel_continuous"] for r in rr])),
          "median_abs_action_change": float(np.median([r["mean_abs_action_change"] for r in rr])),
          "median_frac_bursts_gt_400ms": float(np.median([r["frac_bursts_gt_400ms"] for r in rr])),
          "safety_limit_hits": int(sum(r["safety_limit_hits"] for r in rr)), "failed_episodes": int(sum(r["failed_episodes"] for r in rr))}
    summ[nm] = s_
    print(f"  {nm:<11} {s_['mean_return']:8.1f} {100 * s_['median_beta_reduction']:8.1f}% {s_['median_energy_rel_continuous']:11.2f} "
          f"{s_['median_abs_action_change']:6.3f} {s_['median_frac_bursts_gt_400ms']:7.2f} {s_['safety_limit_hits']:6d} {s_['failed_episodes']:6d}")
pc = {r["patient_id"]: r["mean_return"] for r in pooled("post_cond")}
diff = {}
for nm in ORDER[1:-1]:
    rr = pooled(nm); d = [pc[r["patient_id"]] - r["mean_return"] for r in rr]
    diff[nm] = {"median_paired_difference": float(np.median(d)), "patients_post_cond_better": int(sum(x > 0 for x in d)), "n": len(d)}
print("\nPosterior-conditioned minus each (paired per patient, descriptive, dev):")
for nm, v in diff.items():
    print(f"  vs {nm:<11} median {v['median_paired_difference']:+6.2f}, better in {v['patients_post_cond_better']}/{v['n']}")
complete = len(sel) == 3 * len(SEEDS) + NPR * len(SEEDS) and all(summ[nm]["n_patients"] == (NPR if nm == "post_rand" else N_PAT) for nm in ORDER)
pv.write_json(R / "results/phase6/metrics/dev_scores.json",
              {"selection": sel, "summary": summ, "post_cond_minus": diff, "phase7_post_rand_budget": {"per_seed": bud, "budget": B7,
               "cost_hours_150x3": cost_h}, "table_complete": complete, "PASS": complete,
               "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=SEEDS[0], params={}, extra={"step": "6.5"},
                                                  require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
LBL = {"none": "No\nstimulation", "continuous": "Continuous", "single": "Single\nthreshold", "dual": "Dual\nthreshold", "pi": "PI",
       "nominal": "Nominal\nRL", "prior_rand": "Prior-rand.\nRL", "post_rand": "Post.-rand.\nRL*", "post_cond": "Post.-cond.\nRL"}
fig, ax = plt.subplots(figsize=(7.2, 2.6))
rng = np.random.default_rng(0)
for i, nm in enumerate(ORDER):
    v = [r["mean_return"] for r in pooled(nm)]
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=6, alpha=0.5, color="#e6550d" if nm == "post_cond" else "#6b6b6b", lw=0)
    ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="black", lw=1.4)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LBL[n] for n in ORDER])
ax.set_ylabel("Return per patient (30 s)")
ax.set_title(f"Dev scores, new seeds ({N_PAT} patients x {N_EP} episodes; RL pooled over 3 seeds; *{NPR} patients)")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase6/figures/dev_scores.{ext}")
print("\nSTEP 6.5 PASS (frozen checkpoints; dev scores table complete)" if complete else "\nSTEP 6.5 FAIL")
