"""Phase 6 RL training on the locked spiking environment (steps 6.2-6.4), one policy type and seed per call.

Usage: python scripts/p6_train.py --policy {nominal,prior_rand,post_cond} [--seeds 2000,2001,2002]
Definitions (CHANGE_LOG, written before the runs):
  hyperparameters configs/phase6_td3.yaml (chosen in step 6.1 on the mean-field environment only).
  worlds   nominal     population-average parameters = mean of the 50 dev patients' true OFF parameters in unit space,
                       mapped to physical units (the dev cohort is the available sample of the population);
           prior_rand  a new draw from prior v2 for every environment and episode;
           post_cond   every environment and episode: a dev patient drawn uniformly, then one of its 1,000 posterior
                       samples (posteriors_dev.npz samples_phys_off) as the simulator parameters; the observation is
                       extended with that patient's 20-number summary (OFF) -> 33 inputs.
           In all worlds a new network instance per environment and episode.
  training 256 parallel environments (fixed shapes; <= 512 per the Phase 5 crash rule), 100-step (10 s) episodes, all
           environments reset together. Network seeds 11,000,000 + 1,000,000 x run + 256 x episode + env; episode seeds
           10,000,000 + 100,000 x run + episode; torch seed = seed; numpy seed = seed + 100.
  checkpoint every 200,000 transitions (about 15-20 min at the measured 285 steps/s; PREREGISTRATION: every 15-30 min,
           defined in transitions so runs are reproducible). Each training segment runs in its own subprocess and
           saves weights, optimizer states, replay buffer and generator states, so a crash restarts from the last
           checkpoint (crashes logged).
  evaluation of every checkpoint (own subprocess): 50 dev patients x 5 episodes x 30 s, true OFF parameters, networks
           10,600,000 + 5 x patient + episode, episode seed 10,610,000 (identical for all checkpoints, policies and
           seeds); post_cond receives the patient's summary. Reference: continuous A 0.15 on the same episodes.
  length   at least the 6.1 budget (250,000); training continues checkpoint by checkpoint until CONVERGED or 5,000,000
           transitions (PREREGISTRATION cap from row 5.2).
  converged the last 3 checkpoint evaluations within 5 % of their mean AND that mean above continuous DBS's return.
  target   (plan) converges in all 3 seeds. A seed that reaches 5 M unconverged is recorded, and the plan's RL checks
           (reward scale, observations, action limits, episode length) are applied before anything else.
Outputs: results/phase6/models/<policy>/seed<k>/ckpt_<n>.pt (actor weights), results/phase6/metrics/train_<policy>.json,
         results/phase6/figures/learning_<policy>.{pdf,png}; full training state in data/p6_runs/<policy>/seed<k>/.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

A = sys.argv
DEV = "--dev" in A
R = pv.ROOT
POLICY = A[A.index("--policy") + 1]
SEEDS = [int(s) for s in A[A.index("--seeds") + 1].split(",")] if "--seeds" in A else [2000, 2001, 2002]
RUN_ID = {"nominal": 0, "prior_rand": 1, "post_cond": 2}[POLICY]
HP = yaml.safe_load((R / "configs/phase6_td3.yaml").read_text())
NE, TS, CK, MAXT, NP_EV, NE_EV, TEV = (4, 5, 40, 200, 2, 1, 5) if DEV else (256, 100, 200_000, 5_000_000, 50, 5, 300)
MINT = 80 if DEV else max(250_000, HP["spiking_training_transitions"])
WARM = 20 if DEV else HP["warmup_transitions"]
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
RUN = R / ("tmp_dev_p6" if DEV else "data/p6_runs") / POLICY
MOD = R / "results/phase6/models" / POLICY
OBS = 33 if POLICY == "post_cond" else 13


def world():
    from dbsrl.cohort.prior import Prior
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); pr = Prior()
    nominal = pr.from_unit(np.clip(pr.to_unit(D["theta_off"]), 0, 1).mean(0, keepdims=True)).astype(np.float32)
    P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
    Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
    ids = [str(i) for i in P["patient_id"]]
    summ = np.stack([Z["vectors"][keys.index(f"{p}_OFF")] for p in ids]).astype(np.float32)
    return pr, nominal, P["samples_phys_off"].astype(np.float32), summ, D["theta_off"].astype(np.float32)


def env_make(B, params, ctx, T, net_seeds):
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds(net_seeds)
    return BatchedDBSEnv(be, params, dev, rw["sigma_ref"]["spiking"], episode_steps=T, lam=rw["lambda_main"], mu=rw["mu"],
                         context=ctx, **KW)


def segment(seed):
    """Train from the last checkpoint to the next one, then save the full state."""
    import torch
    from dbsrl.rl.td3 import TD3, ReplayBuffer
    pr, nominal, samples, summ, _ = world()
    run = RUN / f"seed{seed}"; run.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent = TD3(OBS, hidden=tuple(HP["hidden"]), lr=HP["lr"], gamma=HP["gamma"], tau=HP["tau"], policy_noise=HP["policy_noise"],
                noise_clip=HP["noise_clip"], policy_delay=HP["policy_delay"], device=dev, seed=seed)
    buf = ReplayBuffer(OBS, HP["buffer"] if not DEV else 1000, dev); rng = np.random.default_rng(seed + 100)
    st = {"done": 0, "ep": 0, "debt": 0.0, "it": 0}
    if (run / "state.json").exists():
        st = json.loads((run / "state.json").read_text())
        ck = torch.load(run / "state.pt", map_location=dev, weights_only=False)
        for k in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t"):
            getattr(agent, k).load_state_dict(ck[k])
        agent.opt_a.load_state_dict(ck["opt_a"]); agent.opt_q.load_state_dict(ck["opt_q"]); agent.it = st["it"]
        z = np.load(run / "buffer.npz")
        for k in ("o", "o2", "u", "r", "d"):
            getattr(buf, k)[:] = z[k]
        buf.n, buf.i = int(z["n"]), int(z["i"]); rng.bit_generator.state = json.loads((run / "rng.json").read_text())
    k_run = seed - 2000                                                 # 0, 1, 2 for seeds 2000-2002
    target = st["done"] + CK

    def new_episode():
        B = NE; e = st["ep"]; g = np.random.default_rng([seed, e])
        if POLICY == "nominal":
            prm, ctx = np.repeat(nominal, B, 0), None
        elif POLICY == "prior_rand":
            prm, ctx = pr.sample(B, g).astype(np.float32), None
        else:
            pi = g.integers(0, len(samples), B); si = g.integers(0, samples.shape[1], B)
            prm, ctx = samples[pi, si], summ[pi]
        nets = 11_000_000 + 1_000_000 * (3 * RUN_ID + k_run) + 256 * e + np.arange(B)
        if holder["env"] is None:                                       # one environment (one compiled shape) per segment
            holder["env"] = env_make(B, prm, ctx, TS, nets)
        env = holder["env"]; env.params = np.asarray(prm, np.float32)
        env.context = None if ctx is None else np.asarray(ctx, np.float32); env.be.set_network_seeds(nets)
        o, _ = env.reset(10_000_000 + 100_000 * (3 * RUN_ID + k_run) + e)
        return env, o

    holder = {"env": None}
    env, o = new_episode()
    while st["done"] < target:
        u = rng.uniform(-1, 1, NE) if st["done"] < WARM else np.clip(agent.act_u(o) + rng.normal(0, HP["exploration_noise"], NE), -1, 1)
        o2, r, term, trunc, _ = env.step((np.clip(u, -1, 1) + 1) / 2)
        buf.add_batch(o, u[:, None], r[:, None], o2, term[:, None].astype(np.float32)); st["done"] += NE; o = o2
        if st["done"] >= WARM:
            st["debt"] += NE * HP["updates_per_transition"]
            while st["debt"] >= 1:
                agent.update(buf, min(HP["batch"], buf.n), rng); st["debt"] -= 1
        if trunc[0]:
            st["ep"] += 1; env, o = new_episode()
    st["it"] = agent.it
    torch.save({**agent.state_dict(), "opt_a": agent.opt_a.state_dict(), "opt_q": agent.opt_q.state_dict()}, run / "state.pt")
    np.savez(run / "buffer.npz", o=buf.o, o2=buf.o2, u=buf.u, r=buf.r, d=buf.d, n=buf.n, i=buf.i)
    (run / "rng.json").write_text(json.dumps(rng.bit_generator.state))
    m = MOD / f"seed{seed}"; m.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": agent.actor.state_dict(), "obs_dim": OBS, "hidden": HP["hidden"], "policy": POLICY, "seed": seed,
                "transitions": st["done"]}, m / f"ckpt_{st['done']:08d}.pt")
    (run / "state.json").write_text(json.dumps(st))                    # written last: marks the checkpoint complete


def evaluate(path):
    """Mean return over 50 dev patients x 5 episodes (true OFF parameters); path None = continuous A 0.15."""
    import torch
    from dbsrl.rl.td3 import mlp
    import torch.nn as nn
    pr, nominal, samples, summ, theta = world()
    J = [(p, e) for p in range(NP_EV) for e in range(NE_EV)]
    prm = theta[[p for p, _ in J]]; ctx = summ[[p for p, _ in J]] if POLICY == "post_cond" else None
    env = env_make(len(J), prm, ctx, TEV, [10_600_000 + 5 * p + e for p, e in J]); o, _ = env.reset(10_610_000)
    if path is not None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        actor = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); actor.load_state_dict(ck["actor"]); actor.eval()
        act = lambda ob: (actor(torch.as_tensor(ob)).detach().numpy()[:, 0] + 1) / 2
    else:
        act = lambda ob: np.full(len(J), 0.15)
    ret = np.zeros(len(J))
    for _ in range(TEV):
        o, r, *_ = env.step(act(o)); ret += r
    per_patient = ret.reshape(NP_EV, NE_EV).mean(1)
    return float(per_patient.mean()), per_patient.tolist()


if "--segment" in A:
    try:
        segment(int(A[A.index("--segment") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)
if "--eval" in A:
    try:
        p = A[A.index("--eval") + 1]; out = A[A.index("--out") + 1]
        m, pp = evaluate(None if p == "continuous" else p)
        pathlib.Path(out).write_text(json.dumps({"mean": m, "per_patient": pp}))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
RUN.mkdir(parents=True, exist_ok=True)


def sub(args, tries=3):
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--policy", POLICY, "--seeds",
           ",".join(map(str, SEEDS))] + args + (["--dev"] if DEV else [])
    for att in range(1, tries + 1):
        rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc == 0:
            return att
        print(f"    attempt {att} ended with return code {rc}", flush=True)
    sys.exit(f"{args} failed {tries} times (resumable: rerun the script)")


ref_f = RUN / "eval_continuous.json"
if not ref_f.exists():
    sub(["--eval", "continuous", "--out", str(ref_f)])
REF = json.loads(ref_f.read_text())["mean"]
print(f"{POLICY}: continuous DBS (A 0.15) dev return {REF:.1f} (50 dev patients x 5 x 30 s)", flush=True)
summary = {}
for seed in SEEDS:
    log = RUN / f"seed{seed}" / "evals.json"; (RUN / f"seed{seed}").mkdir(parents=True, exist_ok=True)
    ev = json.loads(log.read_text()) if log.exists() else []; crashes = 0; t0 = time.time()
    while True:
        st_f = RUN / f"seed{seed}" / "state.json"
        done = json.loads(st_f.read_text())["done"] if st_f.exists() else 0
        if len(ev) and ev[-1]["transitions"] == done:
            tail = [e["mean"] for e in ev[-3:]]; m = float(np.mean(tail))
            conv = len(ev) >= 3 and all(abs(x - m) <= 0.05 * abs(m) for x in tail) and m > REF
            if (conv and done >= MINT) or done >= MAXT:
                break
            crashes += sub(["--segment", str(seed)]) - 1
            continue
        if done == 0 or not len(ev) or ev[-1]["transitions"] != done:
            if done > 0:
                ck = MOD / f"seed{seed}" / f"ckpt_{done:08d}.pt"; out = RUN / f"seed{seed}" / f"eval_{done:08d}.json"
                if not out.exists():
                    sub(["--eval", str(ck), "--out", str(out)])
                d = json.loads(out.read_text()); ev.append({"transitions": done, **d}); log.write_text(json.dumps(ev))
                print(f"  seed {seed}: {done:,} transitions, dev return {d['mean']:.1f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            else:
                crashes += sub(["--segment", str(seed)]) - 1
    tail = [e["mean"] for e in ev[-3:]]; m = float(np.mean(tail))
    conv = len(ev) >= 3 and all(abs(x - m) <= 0.05 * abs(m) for x in tail) and m > REF
    summary[seed] = {"converged": bool(conv), "transitions": ev[-1]["transitions"], "last3_mean": m, "evals": ev,
                     "segment_retries": crashes}
    print(f"  seed {seed}: converged {conv} at {ev[-1]['transitions']:,} transitions (last-3 mean {m:.1f} vs continuous {REF:.1f})", flush=True)
PASS = all(v["converged"] for v in summary.values())
pv.write_json(R / f"results/phase6/metrics/train_{POLICY}.json", {"policy": POLICY, "continuous_reference": REF, "seeds": summary,
              "hyperparameters": HP, "PASS": PASS, "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=SEEDS[0],
                                                                                       params={}, extra={"step": POLICY},
                                                                                       require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
TITLE = {"nominal": "Nominal RL", "prior_rand": "Prior-randomized RL", "post_cond": "Posterior-conditioned RL"}[POLICY]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for seed, v in summary.items():
    ax.plot([e["transitions"] / 1e6 for e in v["evals"]], [e["mean"] for e in v["evals"]], "o-", ms=2.5, lw=1.1, label=f"seed {seed}")
ax.axhline(REF, color="#e6550d", ls="--", lw=0.9, label="Continuous 15%")
ax.set_xlabel("Transitions (millions)"); ax.set_ylabel("Dev return (50 patients x 5 x 30 s)"); ax.set_title(TITLE)
ax.legend(loc="lower right")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase6/figures/learning_{POLICY}.{ext}")
print(f"STEP {POLICY} PASS (converged in all seeds)" if PASS else f"STEP {POLICY} FAIL")
