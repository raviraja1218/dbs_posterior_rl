"""Step 6.4b: posterior-randomised RL, one policy per patient (the first 10 dev patients) and seed (2000-2002).

Definitions (CHANGE_LOG, written before the run):
  world    for patient k, every environment and episode uses one of that patient's 1,000 posterior samples (OFF) as
           the simulator parameters; a new network instance per environment and episode; observation 13 inputs (no
           summary: the policy is already specific to the patient).
  training hyperparameters configs/phase6_td3.yaml (step 6.1); one TD3 agent and replay buffer per patient; the 10
           agents of a seed train together in one batch of 10 x 25 = 250 environments (agent k acts on its 25), 100-step
           episodes. Network seeds 30,000,000 + 1,000,000 x (seed-2000) + 256 x episode + env; episode seeds
           13,000,000 + 100,000 x (seed-2000) + episode; torch seed = seed + 10 x k; numpy seed = seed + 100.
  budget   per patient and seed 250,000 transitions (the step 6.1 spiking budget, PREREGISTRATION rule minimum), with a
           checkpoint every 50,000 per agent (5 checkpoints); each segment runs in its own subprocess and saves the
           full state (crash -> restart from the last checkpoint).
  evaluation of every checkpoint on the agent's own patient: 10 episodes x 30 s with the patient's true OFF
           parameters, networks 10,630,000 + 10 x k + episode, episode seed 10,640,000 (identical for all checkpoints and
           seeds); reference continuous 0.15 on the same episodes.
  converged (same rule as 6.2-6.4) last 3 checkpoint evaluations within 5 % of their mean AND that mean above the
           patient's continuous return. Target (plan): converges; unconverged agents are recorded.
  cost     measured wall time per seed -> estimated cost of training posterior-randomised RL per test patient in Phase 7.
Outputs: results/phase6/models/post_rand/seed<k>/<patient>/ckpt_<n>.pt, metrics/train_post_rand.json,
figures/learning_post_rand.{pdf,png}; training state in data/p6_runs/post_rand/."""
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
SEEDS = [int(s) for s in A[A.index("--seeds") + 1].split(",")] if "--seeds" in A else [2000, 2001, 2002]
HP = yaml.safe_load((R / "configs/phase6_td3.yaml").read_text())
NPAT, EPP, TS, CK, BUDGET, NE_EV, TEV = (2, 2, 5, 20, 60, 1, 5) if DEV else (10, 25, 100, 50_000, 250_000, 10, 300)
WARM = 10 if DEV else HP["warmup_transitions"]
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
RUN = R / ("tmp_dev_p6" if DEV else "data/p6_runs") / "post_rand"
MOD = R / "results/phase6/models/post_rand"


def world():
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
    P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
    ids = [str(i) for i in D["patient_id"]]
    assert ids == [str(i) for i in P["patient_id"]], "dev cohort and posterior files list patients in different orders"
    return ids[:NPAT], P["samples_phys_off"][:NPAT].astype(np.float32), D["theta_off"][:NPAT].astype(np.float32)


def env_make(params, T, nets):
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds(nets)
    return BatchedDBSEnv(be, params, dev, rw["sigma_ref"]["spiking"], episode_steps=T, lam=rw["lambda_main"], mu=rw["mu"], **KW)


def segment(seed):
    import torch
    from dbsrl.rl.td3 import TD3, ReplayBuffer
    ids, samples, _ = world(); k_run = seed - 2000
    run = RUN / f"seed{seed}"; run.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agents, bufs = [], []
    for k in range(NPAT):
        ag = TD3(13, hidden=tuple(HP["hidden"]), lr=HP["lr"], gamma=HP["gamma"], tau=HP["tau"], policy_noise=HP["policy_noise"],
                 noise_clip=HP["noise_clip"], policy_delay=HP["policy_delay"], device=dev, seed=seed + 10 * k)
        agents.append(ag); bufs.append(ReplayBuffer(13, BUDGET, dev))
    rng = np.random.default_rng(seed + 100); st = {"done": 0, "ep": 0, "debt": 0.0, "it": [0] * NPAT}
    if (run / "state.json").exists():
        st = json.loads((run / "state.json").read_text())
        for k, (ag, buf) in enumerate(zip(agents, bufs)):
            ck = torch.load(run / f"state_{k}.pt", map_location=dev, weights_only=False)
            for nm in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t"):
                getattr(ag, nm).load_state_dict(ck[nm])
            ag.opt_a.load_state_dict(ck["opt_a"]); ag.opt_q.load_state_dict(ck["opt_q"]); ag.it = st["it"][k]
            z = np.load(run / f"buffer_{k}.npz")
            for nm in ("o", "o2", "u", "r", "d"):
                getattr(buf, nm)[:] = z[nm]
            buf.n, buf.i = int(z["n"]), int(z["i"])
        rng.bit_generator.state = json.loads((run / "rng.json").read_text())
    target = st["done"] + CK; B = NPAT * EPP; holder = {"env": None}

    def new_episode():
        e = st["ep"]; g = np.random.default_rng([seed, 77, e])
        prm = np.concatenate([samples[k, g.integers(0, samples.shape[1], EPP)] for k in range(NPAT)])
        nets = 30_000_000 + 1_000_000 * k_run + 256 * e + np.arange(B)
        if holder["env"] is None:
            holder["env"] = env_make(prm, TS, nets)
        env = holder["env"]; env.params = prm; env.be.set_network_seeds(nets)
        o, _ = env.reset(13_000_000 + 100_000 * k_run + e)
        return env, o

    env, o = new_episode()
    while st["done"] < target:                                    # st["done"] counts transitions per agent
        u = np.empty(B)
        for k, ag in enumerate(agents):
            sl = slice(k * EPP, (k + 1) * EPP)
            u[sl] = (rng.uniform(-1, 1, EPP) if st["done"] < WARM
                     else np.clip(ag.act_u(o[sl]) + rng.normal(0, HP["exploration_noise"], EPP), -1, 1))
        o2, r, term, trunc, _ = env.step((u + 1) / 2)
        for k, buf in enumerate(bufs):
            sl = slice(k * EPP, (k + 1) * EPP)
            buf.add_batch(o[sl], u[sl, None], r[sl, None], o2[sl], term[sl, None].astype(np.float32))
        st["done"] += EPP; o = o2
        if st["done"] >= WARM:
            st["debt"] += EPP * HP["updates_per_transition"]
            while st["debt"] >= 1:
                for ag, buf in zip(agents, bufs):
                    ag.update(buf, min(HP["batch"], buf.n), rng)
                st["debt"] -= 1
        if trunc[0]:
            st["ep"] += 1; env, o = new_episode()
    st["it"] = [ag.it for ag in agents]
    for k, (ag, buf) in enumerate(zip(agents, bufs)):
        torch.save({**ag.state_dict(), "opt_a": ag.opt_a.state_dict(), "opt_q": ag.opt_q.state_dict()}, run / f"state_{k}.pt")
        np.savez(run / f"buffer_{k}.npz", o=buf.o, o2=buf.o2, u=buf.u, r=buf.r, d=buf.d, n=buf.n, i=buf.i)
        m = MOD / f"seed{seed}" / ids[k]; m.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": ag.actor.state_dict(), "obs_dim": 13, "hidden": HP["hidden"], "policy": "post_rand",
                    "patient": ids[k], "seed": seed, "transitions": st["done"]}, m / f"ckpt_{st['done']:08d}.pt")
    (run / "rng.json").write_text(json.dumps(rng.bit_generator.state))
    (run / "state.json").write_text(json.dumps(st))               # written last: marks the checkpoint complete


def evaluate(seed, n):
    """Per-patient mean return over 10 episodes x 30 s with true OFF parameters; seed None = continuous 0.15."""
    import torch
    import torch.nn as nn
    from dbsrl.rl.td3 import mlp
    ids, _, theta = world()
    J = [(k, e) for k in range(NPAT) for e in range(NE_EV)]
    env = env_make(theta[[k for k, _ in J]], TEV, [10_630_000 + 10 * k + e for k, e in J]); o, _ = env.reset(10_640_000)
    if seed is None:
        act = lambda ob: np.full(len(J), 0.15)
    else:
        actors = []
        for k in range(NPAT):
            ck = torch.load(MOD / f"seed{seed}" / ids[k] / f"ckpt_{n:08d}.pt", map_location="cpu", weights_only=False)
            a = mlp(13, 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval(); actors.append(a)

        def act(ob):
            out = np.empty(len(J))
            for k, a in enumerate(actors):
                sl = slice(k * NE_EV, (k + 1) * NE_EV)
                out[sl] = (a(torch.as_tensor(ob[sl])).detach().numpy()[:, 0] + 1) / 2
            return out
    ret = np.zeros(len(J))
    for _ in range(TEV):
        o, r, *_ = env.step(act(o)); ret += r
    return ret.reshape(NPAT, NE_EV).mean(1).tolist()


if "--segment" in A:
    try:
        segment(int(A[A.index("--segment") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)
if "--eval" in A:
    try:
        s = A[A.index("--eval") + 1]; out = A[A.index("--out") + 1]
        pp = evaluate(None, 0) if s == "continuous" else evaluate(int(s), int(A[A.index("--n") + 1]))
        pathlib.Path(out).write_text(json.dumps({"per_patient": pp}))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
RUN.mkdir(parents=True, exist_ok=True)
IDS = world()[0]


def sub(args, tries=3):
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--seeds", ",".join(map(str, SEEDS))] + args \
        + (["--dev"] if DEV else [])
    for att in range(1, tries + 1):
        if subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode == 0:
            return att
        print(f"    attempt {att} failed", flush=True)
    sys.exit(f"{args} failed {tries} times (resumable: rerun the script)")


ref_f = RUN / "eval_continuous.json"
if not ref_f.exists():
    sub(["--eval", "continuous", "--out", str(ref_f)])
REF = json.loads(ref_f.read_text())["per_patient"]
print(f"post_rand: continuous 0.15 per-patient return (10 x 30 s), mean {np.mean(REF):.1f}: " + ", ".join(f"{x:.1f}" for x in REF), flush=True)
summary, timing = {}, {}
for seed in SEEDS:
    d = RUN / f"seed{seed}"; d.mkdir(parents=True, exist_ok=True); log = d / "evals.json"
    ev = json.loads(log.read_text()) if log.exists() else []; crashes = 0; t0 = time.time()
    tf = d / "timing.json"; tm = json.loads(tf.read_text()) if tf.exists() else {"training_s": 0.0, "total_s": 0.0}
    while True:
        st_f = d / "state.json"; done = json.loads(st_f.read_text())["done"] if st_f.exists() else 0
        if done > 0 and (not ev or ev[-1]["transitions"] != done):
            out = d / f"eval_{done:08d}.json"
            if not out.exists():
                sub(["--eval", str(seed), "--n", str(done), "--out", str(out)])
            pp = json.loads(out.read_text())["per_patient"]; ev.append({"transitions": done, "per_patient": pp})
            log.write_text(json.dumps(ev)); tm["total_s"] += time.time() - t0; t0 = time.time(); tf.write_text(json.dumps(tm))
            print(f"  seed {seed}: {done:,} transitions per patient, mean return {np.mean(pp):.1f} "
                  f"({tm['total_s'] / 60:.0f} min)", flush=True)
            continue
        if done >= BUDGET:
            break
        ts = time.time(); crashes += sub(["--segment", str(seed)]) - 1; tm["training_s"] += time.time() - ts
    timing[seed] = {"training_minutes": tm["training_s"] / 60, "total_minutes": tm["total_s"] / 60}
    per = {}
    for k, pid in enumerate(IDS):
        tail = [e["per_patient"][k] for e in ev[-3:]]; m = float(np.mean(tail))
        conv = len(ev) >= 3 and all(abs(x - m) <= 0.05 * abs(m) for x in tail) and m > REF[k]
        per[pid] = {"converged": bool(conv), "last3_mean": m, "continuous": REF[k],
                    "best_checkpoint": int(ev[int(np.argmax([e["per_patient"][k] for e in ev]))]["transitions"]),
                    "best_return": float(max(e["per_patient"][k] for e in ev))}
    summary[seed] = {"patients": per, "evals": ev, "segment_retries": crashes}
    nc = sum(v["converged"] for v in per.values())
    print(f"  seed {seed}: {nc}/{NPAT} patients converged (last-3 mean {np.mean([v['last3_mean'] for v in per.values()]):.1f} "
          f"vs continuous {np.mean(REF):.1f}); {timing[seed]['total_minutes']:.0f} min", flush=True)
PASS = all(v["converged"] for s in summary.values() for v in s["patients"].values())
min_per_patient = float(np.mean([t["total_minutes"] for t in timing.values()]) / NPAT)
cost = {"minutes_per_patient_per_seed": min_per_patient, "hours_per_test_patient_3_seeds": 3 * min_per_patient / 60}
pv.write_json(R / "results/phase6/metrics/train_post_rand.json",
              {"policy": "post_rand", "patients": IDS, "continuous_reference": REF, "seeds": summary, "timing": timing,
               "phase7_cost_estimate": cost, "budget_per_patient": BUDGET, "hyperparameters": HP, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=SEEDS[0], params={},
                                                  extra={"step": "6.4b"}, require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for seed, v in summary.items():
    ax.plot([e["transitions"] / 1e3 for e in v["evals"]], [np.mean(e["per_patient"]) for e in v["evals"]], "o-", ms=2.5, lw=1.1,
            label=f"seed {seed}")
ax.axhline(np.mean(REF), color="#e6550d", ls="--", lw=0.9, label="Continuous 15%")
ax.set_xlabel("Transitions per patient (thousands)"); ax.set_ylabel(f"Mean return ({NPAT} patients x 10 x 30 s)")
ax.set_title("Posterior-randomized RL (per patient)"); ax.legend(loc="lower right")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase6/figures/learning_post_rand.{ext}")
print(f"Phase 7 cost estimate: {min_per_patient:.1f} min per patient per seed -> {cost['hours_per_test_patient_3_seeds']:.1f} h per test patient (3 seeds)")
print("STEP post_rand PASS (all patients converged)" if PASS else "STEP post_rand FAIL")
