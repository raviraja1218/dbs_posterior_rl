"""Step 6.1: pilot nominal TD3 on the mean-field environment; tune hyperparameters here only (PREREGISTRATION Sec. 6).

PREREGISTRATION Sec. 6 (printed below) governs. Definitions (CHANGE_LOG step 6.1, written before the run):
  world      Holgado mean-field (pd = 1, locked), frozen reward (lambda 0.5, mu 0.1), sigma_ref 378.762, 256 parallel
             environments, training episodes 100 steps (10 s); all environments reset together, new episode seed each
             time (10,000,000 + 1,000 x run + episode).
  grid (16)  lr {3e-4, 1e-3} x exploration noise {0.1, 0.2} (actor-output units) x hidden {2x256, 3x256} x updates per
             transition {1/8, 1/4}; fixed: batch 256, gamma 0.99, tau 0.005, policy noise 0.2, noise clip 0.5, policy
             delay 2, buffer 1 M, 10,000 random warm-up transitions.
  runs       3 seeds per setting (torch 2000/2001/2002; numpy 2100 + run), 300,000 transitions each, one run per
             subprocess (resumable); evaluation every 10,000 transitions on the same 32 fixed episodes (seed 10,500,000,
             deterministic policy). References on those episodes: uniform random actions; continuous A 0.15.
  plateau    the last 20 % of evaluations (6 of 30) all within 5 % of their mean; plateau return = that mean.
  choice     setting with the highest plateau return averaged over its 3 seeds.
  target     (plan) the chosen setting's learning curve rises and plateaus in all 3 seeds and beats random actions and
             continuous DBS on reward: every seed plateaus, and every seed's plateau return > random and > continuous.
  budget     (rule for 6.2-6.4) plateau point = first evaluation from which all later evaluations stay within 5 % of the
             final plateau return (mean over the chosen setting's seeds, in transitions); spiking training length =
             2 x plateau point, rounded up to a multiple of 250,000, at most 5,000,000.
  If TD3 fails: the plan's checks (reward scale, observations, action limits, episode length), then hyperparameters,
  only then SAC (recorded).
Outputs: results/phase6/tables/hyperparams.csv (Table S3), results/phase6/figures/pilot_learning_curves.{pdf,png},
         results/phase6/metrics/pilot.json, configs/phase6_td3.yaml
"""
import csv
import itertools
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

DEV = "--dev" in sys.argv
PART = "--run" in sys.argv
R = pv.ROOT
GRID = [dict(lr=lr, expl=ex, hidden=h, utd=u) for lr, ex, h, u in
        itertools.product((3e-4, 1e-3), (0.1, 0.2), ((256, 256), (256, 256, 256)), (1 / 8, 1 / 4))]
SEEDS = (2000, 2001, 2002)
NE, TS, NTOT, WARM, EVERY, NEVAL = (8, 10, 640, 80, 160, 4) if DEV else (256, 100, 300_000, 10_000, 10_000, 32)
if DEV:
    GRID = GRID[:2]; SEEDS = (2000, 2001)
OUT = pathlib.Path("/tmp/p6_1_dev") if DEV else R / "data/p6_pilot"; OUT.mkdir(parents=True, exist_ok=True)
RUNS = [(g, s) for g in range(len(GRID)) for s in SEEDS]


def make_env(B):
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_meanfield import MeanFieldBackend
    rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = MeanFieldBackend()
    return BatchedDBSEnv(be, be.default_params(B, pd=1.0), dev, rw["sigma_ref"]["meanfield_holgado"], episode_steps=TS,
                         lam=rw["lambda_main"], mu=rw["mu"])


def evaluate(policy, env):
    o, _ = env.reset(10_500_000); ret = np.zeros(env.B); g = np.random.default_rng(10_500_000)
    for _ in range(TS):
        o, r, *_ = env.step(policy(o, g)); ret += r
    return ret


def run(i):
    import torch
    from dbsrl.rl.td3 import TD3, ReplayBuffer
    g, seed = RUNS[i]; hp = GRID[g]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent = TD3(13, hidden=hp["hidden"], lr=hp["lr"], device=dev, seed=seed)
    buf = ReplayBuffer(13, min(1_000_000, NTOT), dev); rng = np.random.default_rng(2100 + i)
    env, ev = make_env(NE), make_env(NEVAL)
    o, _ = env.reset(10_000_000 + 1000 * i); done = ep = 0; debt = 0.0; evals = []; t0 = time.time()
    while done < NTOT:
        u = rng.uniform(-1, 1, NE) if done < WARM else np.clip(agent.act_u(o) + rng.normal(0, hp["expl"], NE), -1, 1)
        o2, r, term, trunc, _ = env.step(TD3.to_action(u))
        buf.add_batch(o, u[:, None], r[:, None], o2, term[:, None].astype(np.float32)); done += NE; o = o2
        if done >= WARM:
            debt += NE * hp["utd"]
            while debt >= 1:
                agent.update(buf, 256 if not DEV else 32, rng); debt -= 1
        if trunc[0]:
            ep += 1; o, _ = env.reset(10_000_000 + 1000 * i + ep)
        if done // EVERY > len(evals):
            evals.append((done, float(evaluate(lambda ob, g_: TD3.to_action(agent.act_u(ob)), ev).mean())))
    (OUT / f"run_{i:03d}.json").write_text(json.dumps({"setting": g, "seed": seed, "evals": evals, "wall_s": time.time() - t0}))
    torch.save(agent.state_dict(), OUT / f"run_{i:03d}.pt")


if PART:
    try:
        run(int(sys.argv[sys.argv.index("--run") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
txt = (R / "PREREGISTRATION.md").read_text()
sec6 = txt[txt.find("## 6. RL"):txt.find("## 7.")] if "## 6. RL" in txt else "(Sec. 6 not found)"
print("PREREGISTRATION Sec. 6:\n" + sec6.strip())
t0 = time.time()
for i in range(len(RUNS)):
    f = OUT / f"run_{i:03d}.json"
    for att in (1, 2, 3):
        if f.exists():
            break
        cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--run", str(i)] + (["--dev"] if DEV else [])
        rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc != 0:
            print(f"  run {i + 1}/{len(RUNS)}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"run {i} failed 3 times (resumable: rerun the script)")
    d = json.loads(f.read_text())
    print(f"  run {i + 1}/{len(RUNS)} (setting {d['setting']}, seed {d['seed']}): final eval {d['evals'][-1][1]:.1f}, "
          f"{d['wall_s'] / 60:.1f} min; total {(time.time() - t0) / 60:.0f} min", flush=True)

ev = make_env(NEVAL)
ref_rand = float(evaluate(lambda ob, g: g.uniform(0, 1, NEVAL), ev).mean())
ref_cont = float(evaluate(lambda ob, g: np.full(NEVAL, 0.15), ev).mean())
res = {}
for i, (g, s) in enumerate(RUNS):
    d = json.loads((OUT / f"run_{i:03d}.json").read_text()); x = np.array([e[1] for e in d["evals"]]); n = max(1, int(round(0.2 * len(x))))
    tail = x[-n:]; m = tail.mean(); plateau = bool(np.all(np.abs(tail - m) <= 0.05 * abs(m)))
    ok = np.abs(x - m) <= 0.05 * abs(m); first = len(x) - 1
    while first > 0 and ok[first - 1:].all():
        first -= 1
    res.setdefault(g, []).append({"seed": s, "plateau": plateau, "plateau_return": float(m), "first_eval": float(x[0]),
                                  "plateau_point": int(d["evals"][first][0]), "curve": d["evals"]})
score = {g: np.mean([r["plateau_return"] for r in v]) for g, v in res.items()}
best = max(score, key=score.get); B = res[best]
rises = all(r["plateau_return"] > r["first_eval"] for r in B)
PASS = all(r["plateau"] for r in B) and all(r["plateau_return"] > ref_rand and r["plateau_return"] > ref_cont for r in B) and rises
pp = float(np.mean([r["plateau_point"] for r in B]))
budget = int(min(5_000_000, max(250_000, np.ceil(2 * pp / 250_000) * 250_000)))
T_ = R / "results/phase6/tables"; T_.mkdir(parents=True, exist_ok=True)
with open(T_ / "hyperparams.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["setting", "lr", "exploration_noise", "hidden", "updates_per_transition", "chosen",
                                    "mean_plateau_return"] + [f"seed{s}_{k}" for s in SEEDS for k in ("plateau", "return")])
    for g in sorted(res):
        h = GRID[g]
        w.writerow([g, h["lr"], h["expl"], "x".join(map(str, h["hidden"])), h["utd"], g == best, score[g]]
                   + [v for r in res[g] for v in (r["plateau"], r["plateau_return"])])
hp = GRID[best]
cfg = {"algorithm": "TD3 (src/dbsrl/rl/td3.py)", "chosen_by": "step 6.1 mean-field pilot (CHANGE_LOG)", "lr": hp["lr"],
       "exploration_noise": hp["expl"], "hidden": list(hp["hidden"]), "updates_per_transition": hp["utd"], "batch": 256,
       "gamma": 0.99, "tau": 0.005, "policy_noise": 0.2, "noise_clip": 0.5, "policy_delay": 2, "buffer": 1_000_000,
       "warmup_transitions": 10_000, "spiking_training_transitions": budget, "plateau_point_meanfield": pp}
if not DEV:
    (R / "configs/phase6_td3.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
pv.write_json(R / "results/phase6/metrics/pilot.json", {"grid": GRID, "scores": {str(k): v for k, v in score.items()}, "chosen": best,
              "chosen_seeds": B, "reference_random": ref_rand, "reference_continuous_0.15": ref_cont, "rises": rises,
              "budget": budget, "PASS": PASS, "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=2000, params={},
                                                                                extra={"step": "6.1"}, require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for g, v in res.items():
    c = np.mean([[e[1] for e in r["curve"]] for r in v], 0); xs = [e[0] / 1000 for e in v[0]["curve"]]
    ax[0].plot(xs, c, color="#2171b5" if g == best else "#cccccc", lw=1.4 if g == best else 0.7, zorder=3 if g == best else 1)
for a_ in ax:
    a_.axhline(ref_rand, color="#999999", ls=":", lw=0.9); a_.axhline(ref_cont, color="#e6550d", ls="--", lw=0.9)
for k, r in enumerate(B):
    ax[1].plot([e[0] / 1000 for e in r["curve"]], [e[1] for e in r["curve"]], lw=1.1, label=f"seed {r['seed']}")
ax[0].set_title("All 16 settings (seed mean); chosen in blue"); ax[1].set_title("Chosen setting, 3 seeds")
for a_ in ax:
    a_.set_xlabel("Transitions (thousands)")
ax[0].set_ylabel("Evaluation return (32 episodes, 10 s)")
ax[1].plot([], [], color="#999999", ls=":", label="Random actions"); ax[1].plot([], [], color="#e6550d", ls="--", label="Continuous 15%")
ax[1].legend(loc="lower right")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase6/figures/pilot_learning_curves.{ext}")
print(f"references on the evaluation episodes: random {ref_rand:.1f}, continuous 0.15 {ref_cont:.1f}")
for g in sorted(score, key=score.get, reverse=True)[:5]:
    print(f"  setting {g} {GRID[g]}: mean plateau return {score[g]:.1f}; plateaus {[r['plateau'] for r in res[g]]}")
print(f"chosen setting {best}: {hp}; seeds plateau {[r['plateau'] for r in B]}, plateau returns "
      f"{[round(r['plateau_return'], 1) for r in B]}, rises {rises}; plateau point {pp:,.0f} transitions -> spiking budget {budget:,}")
print("STEP 6.1 PASS" if PASS else "STEP 6.1 FAIL")
