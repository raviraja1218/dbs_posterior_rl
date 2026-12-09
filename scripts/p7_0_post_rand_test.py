"""Step 7.0 (before unsealing): posterior-randomised RL for the 150 test patients, from their recordings only.

Definitions (CHANGE_LOG, written before the run; PREREGISTRATION Secs. 2, 4 and 7 printed first):
  world    for test patient k, every environment and episode uses one of that patient's 1,000 posterior samples (OFF,
           results/phase4/posteriors/test/posteriors_test.npz: computed from the recording only); new network per
           environment and episode; 13 inputs. No sealed truth is read (the seal is verified before and after).
  recipe   frozen Phase 6 recipe (scripts/p6_4b_post_rand.py): configs/phase6_td3.yaml, one TD3 agent and buffer per
           patient, 10 patients x 25 environments per batch, 100-step episodes, warm-up 10,000 per agent.
  budget   50,000 transitions per patient and seed (plan rule applied at step 6.5), 3 seeds (labels 2000-2002).
           Two 25,000 segments per group, each in its own subprocess with full state saved (crash -> resume).
  final    the last checkpoint (50,000) is the frozen policy: selection by return would need a world, and the only
           allowed worlds are the posterior samples; no test truth is used for any choice.
  seeds    groups of 10 patients in posterior-file order (15 groups); torch seed 3000 + 1000 x run + patient index;
           numpy 3500 + 1000 x run + group; networks 50,000,000 + 1,000,000 x run + 10,000 x group + 256 x episode +
           env; episode seeds 51,000,000 + 100,000 x run + 1,000 x group + episode (run = seed - 2000).
  record   per patient: mean training-episode return over the last 5 episodes (posterior world), wall time; cost.
Outputs: results/phase7/models/post_rand/seed<k>/<patient>/final.pt (+ ckpt_*), results/phase7/metrics/
post_rand_test_training.json; training state in data/p7_post_rand/."""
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

A = sys.argv
DEV = "--dev" in A
R = pv.ROOT
SEEDS = [2000, 2001, 2002]
HP = yaml.safe_load((R / "configs/phase6_td3.yaml").read_text())
G, EPP, TS, CK, BUDGET = (2, 2, 5, 20, 40) if DEV else (10, 25, 100, 25_000, 50_000)
WARM = 10 if DEV else HP["warmup_transitions"]
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
RUN = R / ("tmp_dev_p7" if DEV else "data/p7_post_rand")
MOD = R / "results/phase7/models/post_rand"
P = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz")
IDS = [str(i) for i in P["patient_id"]]
NG = int(np.ceil(len(IDS) / G))


def env_make(params, nets):
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds(nets)
    return BatchedDBSEnv(be, params, dev, rw["sigma_ref"]["spiking"], episode_steps=TS, lam=rw["lambda_main"], mu=rw["mu"], **KW)


def segment(seed, g):
    import torch
    from dbsrl.rl.td3 import TD3, ReplayBuffer
    k_run = seed - 2000; idx = list(range(g * G, min((g + 1) * G, len(IDS)))); n = len(idx)
    samples = P["samples_phys_off"][idx].astype(np.float32)
    run = RUN / f"seed{seed}" / f"group{g:02d}"; run.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agents, bufs = [], []
    for j, k in enumerate(idx):
        agents.append(TD3(13, hidden=tuple(HP["hidden"]), lr=HP["lr"], gamma=HP["gamma"], tau=HP["tau"], policy_noise=HP["policy_noise"],
                          noise_clip=HP["noise_clip"], policy_delay=HP["policy_delay"], device=dev, seed=3000 + 1000 * k_run + k))
        bufs.append(ReplayBuffer(13, BUDGET, dev))
    rng = np.random.default_rng(3500 + 1000 * k_run + g)
    st = {"done": 0, "ep": 0, "debt": 0.0, "it": [0] * n, "ep_returns": [[] for _ in range(n)]}
    if (run / "state.json").exists():
        st = json.loads((run / "state.json").read_text())
        for j, (ag, buf) in enumerate(zip(agents, bufs)):
            ck = torch.load(run / f"state_{j}.pt", map_location=dev, weights_only=False)
            for nm in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t"):
                getattr(ag, nm).load_state_dict(ck[nm])
            ag.opt_a.load_state_dict(ck["opt_a"]); ag.opt_q.load_state_dict(ck["opt_q"]); ag.it = st["it"][j]
            z = np.load(run / f"buffer_{j}.npz")
            for nm in ("o", "o2", "u", "r", "d"):
                getattr(buf, nm)[:] = z[nm]
            buf.n, buf.i = int(z["n"]), int(z["i"])
        rng.bit_generator.state = json.loads((run / "rng.json").read_text())
    target = st["done"] + CK; B = n * EPP; holder = {"env": None}

    def new_episode():
        e = st["ep"]; gg = np.random.default_rng([seed, 707, g, e])
        prm = np.concatenate([samples[j, gg.integers(0, samples.shape[1], EPP)] for j in range(n)])
        nets = 50_000_000 + 1_000_000 * k_run + 10_000 * g + 256 * e + np.arange(B)
        if holder["env"] is None:
            holder["env"] = env_make(prm, nets)
        env = holder["env"]; env.params = prm; env.be.set_network_seeds(nets)
        o, _ = env.reset(51_000_000 + 100_000 * k_run + 1_000 * g + e)
        return env, o

    env, o = new_episode(); ep_ret = np.zeros(B)
    while st["done"] < target:
        u = np.empty(B)
        for j, ag in enumerate(agents):
            sl = slice(j * EPP, (j + 1) * EPP)
            u[sl] = (rng.uniform(-1, 1, EPP) if st["done"] < WARM
                     else np.clip(ag.act_u(o[sl]) + rng.normal(0, HP["exploration_noise"], EPP), -1, 1))
        o2, r, term, trunc, _ = env.step((u + 1) / 2); ep_ret += r
        for j, buf in enumerate(bufs):
            sl = slice(j * EPP, (j + 1) * EPP)
            buf.add_batch(o[sl], u[sl, None], r[sl, None], o2[sl], term[sl, None].astype(np.float32))
        st["done"] += EPP; o = o2
        if st["done"] >= WARM:
            st["debt"] += EPP * HP["updates_per_transition"]
            while st["debt"] >= 1:
                for ag, buf in zip(agents, bufs):
                    ag.update(buf, min(HP["batch"], buf.n), rng)
                st["debt"] -= 1
        if trunc[0]:
            for j in range(n):
                st["ep_returns"][j].append(float(ep_ret[j * EPP:(j + 1) * EPP].mean()))
            ep_ret[:] = 0; st["ep"] += 1; env, o = new_episode()
    st["it"] = [ag.it for ag in agents]
    for j, (ag, buf) in enumerate(zip(agents, bufs)):
        torch.save({**ag.state_dict(), "opt_a": ag.opt_a.state_dict(), "opt_q": ag.opt_q.state_dict()}, run / f"state_{j}.pt")
        np.savez(run / f"buffer_{j}.npz", o=buf.o, o2=buf.o2, u=buf.u, r=buf.r, d=buf.d, n=buf.n, i=buf.i)
        m = MOD / f"seed{seed}" / IDS[idx[j]]; m.mkdir(parents=True, exist_ok=True)
        ck = {"actor": ag.actor.state_dict(), "obs_dim": 13, "hidden": HP["hidden"], "policy": "post_rand", "patient": IDS[idx[j]],
              "seed": seed, "transitions": st["done"]}
        torch.save(ck, m / f"ckpt_{st['done']:08d}.pt")
        if st["done"] >= BUDGET:
            torch.save(ck, m / "final.pt")
    (run / "rng.json").write_text(json.dumps(rng.bit_generator.state))
    (run / "state.json").write_text(json.dumps(st))               # written last: marks the checkpoint complete


if "--segment" in A:
    try:
        segment(int(A[A.index("--segment") + 1]), int(A[A.index("--group") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6 if DEV else 7):                                 # staging copy has no Phase 6 lock
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)


def seal_ok():
    ref = {}
    for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
        m_ = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
        if m_:
            ref[m_.group(2)] = m_.group(1)
    return bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items()), len(ref)


txt = (R / "PREREGISTRATION.md").read_text().splitlines()
for sec in (2, 4, 7):
    keep = []
    for ln in txt:
        num = re.match(r"^#+\s*(?:Sec(?:tion)?\.?\s*)?(\d+)", ln)
        if num:
            if keep and int(num.group(1)) != sec:
                break
            if int(num.group(1)) == sec:
                keep.append(ln); continue
        if keep:
            keep.append(ln)
    print(f"PREREGISTRATION Sec. {sec}:\n" + ("\n".join(keep).strip() if keep else "(not found)") + "\n", flush=True)
ok0, nseal = seal_ok()
print(f"seal before: {'unchanged' if ok0 else 'CHANGED'} ({nseal} files); {len(IDS)} test patients, {NG} groups x {len(SEEDS)} seeds", flush=True)
if not ok0:
    sys.exit("seal changed: stop")
RUN.mkdir(parents=True, exist_ok=True)
tf = RUN / "timing.json"; tm = json.loads(tf.read_text()) if tf.exists() else {}
t_all = time.time(); retries = 0
for seed in SEEDS:
    for g in range(NG):
        key = f"{seed}_{g}"
        while True:
            sf = RUN / f"seed{seed}" / f"group{g:02d}" / "state.json"
            done = json.loads(sf.read_text())["done"] if sf.exists() else 0
            if done >= BUDGET:
                break
            t0 = time.time(); ok = False
            for att in (1, 2, 3):
                rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--segment", str(seed),
                                     "--group", str(g)] + (["--dev"] if DEV else []),
                                    env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
                if rc == 0:
                    ok = True; break
                retries += 1; print(f"    seed {seed} group {g}: attempt {att} ended with return code {rc}", flush=True)
            if not ok:
                sys.exit(f"seed {seed} group {g} failed 3 times (resumable: rerun)")
            tm[key] = tm.get(key, 0.0) + time.time() - t0; tf.write_text(json.dumps(tm))
        print(f"  seed {seed}: group {g + 1}/{NG} done ({sum(tm.values()) / 3600:.1f} h total so far)", flush=True)
per = {}
for seed in SEEDS:
    for g in range(NG):
        st = json.loads((RUN / f"seed{seed}" / f"group{g:02d}" / "state.json").read_text())
        for j, k in enumerate(range(g * G, min((g + 1) * G, len(IDS)))):
            per.setdefault(IDS[k], {})[str(seed)] = float(np.mean(st["ep_returns"][j][-5:]))
missing = [f"{s}/{p}" for s in SEEDS for p in IDS if not (MOD / f"seed{s}" / p / "final.pt").exists()]
ok1, _ = seal_ok()
hours = sum(tm.values()) / 3600
PASS = not missing and ok1
pv.write_json(R / "results/phase7/metrics/post_rand_test_training.json",
              {"patients": len(IDS), "seeds": SEEDS, "budget": BUDGET, "training_return_last5_posterior_world": per,
               "missing_final": missing, "seal_unchanged_after": ok1, "hours": hours, "segment_retries": retries, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=3000, params={}, extra={"step": "7.0"},
                                                  require_clean=not DEV)})
vals = [v for d in per.values() for v in d.values()]
print(f"\n{len(IDS)} test patients x {len(SEEDS)} seeds: {len(IDS) * len(SEEDS) - len(missing)} frozen policies; training return "
      f"(posterior world, last 5 episodes) median {np.median(vals):.1f}; {hours:.1f} h; retries {retries}; seal after "
      f"{'unchanged' if ok1 else 'CHANGED'}")
print("STEP 7.0 PASS" if PASS else "STEP 7.0 FAIL")
