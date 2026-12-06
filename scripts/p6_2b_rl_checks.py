"""Step 6.2b: the plan's RL checks after nominal seed 2000 reached the 5 M cap unconverged (rules in CHANGE_LOG,
written before this run). C1 reward scale, C2 observations, C3 action limits, C4 episode length, C5 training world.
Each simulation runs in its own subprocess (Phase 5 crash rule). Also checks that the final checkpoint's 30 s dev
return reproduces its training-log value."""
import json
import os
import pathlib
import subprocess
import sys
import traceback

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

A = sys.argv
DEV = "--dev" in A
R = pv.ROOT
SEED = 2000
RUN = R / ("tmp_dev_p6" if DEV else "data/p6_runs") / "nominal" / f"seed{SEED}"
MOD = R / "results/phase6/models/nominal" / f"seed{SEED}"
OUT = R / ("tmp_dev_p6/checks" if DEV else "data/p6_checks"); OUT.mkdir(parents=True, exist_ok=True)
NP_EV, NE_EV, NNOM = (2, 1, 4) if DEV else (50, 5, 250)
T30, T10 = (5, 2) if DEV else (300, 100)
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
HP = yaml.safe_load((R / "configs/phase6_td3.yaml").read_text())


def world():
    from dbsrl.cohort.prior import Prior
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); pr = Prior()
    nominal = pr.from_unit(np.clip(pr.to_unit(D["theta_off"]), 0, 1).mean(0, keepdims=True)).astype(np.float32)
    return nominal, D["theta_off"].astype(np.float32)


def run_job(job):
    import torch
    import torch.nn as nn
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp
    nominal, theta = world()
    if job["world"] == "dev":
        J = [(p, e) for p in range(NP_EV) for e in range(NE_EV)]
        prm = theta[[p for p, _ in J]]; nets = [10_600_000 + 5 * p + e for p, e in J]; eps = 10_610_000
    else:
        prm = np.repeat(nominal, NNOM, 0); nets = 12_000_000 + np.arange(NNOM); eps = 12_100_000
    rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds(nets)
    env = BatchedDBSEnv(be, prm, dev, rw["sigma_ref"]["spiking"], episode_steps=job["T"], lam=rw["lambda_main"],
                        mu=rw["mu"], **KW)
    o, _ = env.reset(eps); B = len(prm)
    if job["ckpt"]:
        ck = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
        actor = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); actor.load_state_dict(ck["actor"]); actor.eval()
        act = lambda ob: (actor(torch.as_tensor(ob)).detach().numpy()[:, 0] + 1) / 2
    else:
        act = lambda ob: np.full(B, job["A"])
    tot = {k: np.zeros(B) for k in ("total", "beta", "energy", "smooth")}; acts = []; failed = np.zeros(B, bool)
    for _ in range(job["T"]):
        o, r, term, _, info = env.step(act(o))
        for k in tot:
            tot[k] += info["terms"][k]
        acts.append(info["action"]); failed |= term
    a = np.stack(acts, 1)
    res = {k: float(v.mean()) for k, v in tot.items()}
    if job["world"] == "dev":
        res["dev_return_per_patient_mean"] = float(tot["total"].reshape(NP_EV, NE_EV).mean(1).mean())
    res.update(per_step_return=float(tot["total"].mean() / job["T"]), mean_action=float(a.mean()),
               within_episode_sd=float(a.std(1).mean()), share_at_0=float((a <= 0.01).mean()),
               share_at_1=float((a >= 0.99).mean()), mean_abs_change=float(np.abs(np.diff(a, axis=1)).mean()),
               failed=int(failed.sum()), n=int(B), T=job["T"])
    return res


if "--job" in A:
    try:
        job = json.loads(A[A.index("--job") + 1])
        (OUT / f"{job['name']}.json").write_text(json.dumps(run_job(job)))
    except Exception:                                                   # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
ev = json.loads((RUN / "evals.json").read_text())
last = ev[-1]; best = max(ev, key=lambda e: e["mean"])
ck_last = MOD / f"ckpt_{last['transitions']:08d}.pt"; ck_best = MOD / f"ckpt_{best['transitions']:08d}.pt"
print(f"nominal seed {SEED}: final checkpoint {last['transitions']:,} (dev {last['mean']:.1f}), best {best['transitions']:,} "
      f"(dev {best['mean']:.1f})", flush=True)
JOBS = [dict(name="dev30_last", world="dev", ckpt=str(ck_last), A=None, T=T30),
        dict(name="dev30_best", world="dev", ckpt=str(ck_best), A=None, T=T30),
        dict(name="dev30_cont015", world="dev", ckpt=None, A=0.15, T=T30),
        dict(name="dev10_last", world="dev", ckpt=str(ck_last), A=None, T=T10),
        dict(name="dev10_cont015", world="dev", ckpt=None, A=0.15, T=T10),
        dict(name="nom30_last", world="nominal", ckpt=str(ck_last), A=None, T=T30),
        dict(name="nom30_best", world="nominal", ckpt=str(ck_best), A=None, T=T30),
        dict(name="nom30_cont010", world="nominal", ckpt=None, A=0.10, T=T30),
        dict(name="nom30_cont015", world="nominal", ckpt=None, A=0.15, T=T30),
        dict(name="nom30_cont020", world="nominal", ckpt=None, A=0.20, T=T30)]
res = {}
for j in JOBS:
    f = OUT / f"{j['name']}.json"
    for att in range(3):
        if f.exists():
            break
        rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--job", json.dumps(j)]
                            + (["--dev"] if DEV else []), env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc:
            print(f"    {j['name']} attempt {att + 1} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"{j['name']} failed 3 times (resumable: rerun)")
    res[j["name"]] = x = json.loads(f.read_text())
    print(f"  {j['name']:15s} return {x['total']:8.1f}  beta {x['beta']:8.1f}  energy {x['energy']:6.1f}  smooth {x['smooth']:6.1f}"
          f"  mean a {x['mean_action']:.3f}  sd {x['within_episode_sd']:.3f}  at0 {x['share_at_0']:.2f}  at1 {x['share_at_1']:.2f}"
          f"  failed {x['failed']}", flush=True)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from dbsrl.rl.td3 import mlp  # noqa: E402
z = np.load(RUN / "buffer.npz"); n = int(z["n"]); O, U, Rw = z["o"][:n], z["u"][:n], z["r"][:n, 0]
st = torch.load(RUN / "state.pt", map_location="cpu", weights_only=False)
q1 = mlp(O.shape[1] + 1, 1, tuple(HP["hidden"])); q1.load_state_dict(st["q1"])
actor = mlp(O.shape[1], 1, tuple(HP["hidden"]), nn.Tanh()); actor.load_state_dict(st["actor"])
idx = np.random.default_rng(2200).choice(n, min(n, 20000), replace=False)
with torch.no_grad():
    o_t = torch.as_tensor(O[idx]); q = q1(torch.cat([o_t, actor(o_t)], 1)).numpy()[:, 0]
implied = float(Rw.mean() / (1 - HP["gamma"])); ratio = float(q.mean() / implied)
c1 = {"reward_per_step_mean": float(Rw.mean()), "reward_per_step_sd": float(Rw.std()), "reward_min": float(Rw.min()),
      "reward_max": float(Rw.max()), "critic_Q_mean": float(q.mean()), "implied_value": implied, "ratio": ratio,
      "dev30_terms_policy": {k: res["dev30_last"][k] for k in ("beta", "energy", "smooth")},
      "dev30_terms_continuous": {k: res["dev30_cont015"][k] for k in ("beta", "energy", "smooth")},
      "FLAG": not (0.5 <= ratio <= 2.0)}
names = [f"log10_pb_t-{9 - i}" for i in range(10)] + ["aperiodic_exponent", "aperiodic_offset_change", "previous_action"]
sd = O.std(0); atclip = (np.abs(O[:, :10]) >= 2.999).mean(0)
c2 = {"inputs": {nm: {"mean": float(O[:, i].mean()), "sd": float(sd[i]), "min": float(O[:, i].min()), "max": float(O[:, i].max())}
                 for i, nm in enumerate(names)},
      "non_finite": int((~np.isfinite(O)).sum()), "constant_inputs": [names[i] for i in np.where(sd < 1e-6)[0]],
      "beta_history_share_at_clip_max": float(atclip.max())}
c2["FLAG"] = bool(c2["non_finite"] > 0 or c2["constant_inputs"] or c2["beta_history_share_at_clip_max"] > 0.5)
pol = res["dev30_last"]
c3 = {"policy_dev": {k: pol[k] for k in ("mean_action", "within_episode_sd", "share_at_0", "share_at_1", "mean_abs_change")},
      "buffer_share_u_at_limit": float((np.abs(U) >= 0.999).mean()),
      "FLAG": bool(pol["share_at_0"] + pol["share_at_1"] > 0.5)}
d_pol = abs(res["dev10_last"]["per_step_return"] / res["dev30_last"]["per_step_return"] - 1)
d_con = abs(res["dev10_cont015"]["per_step_return"] / res["dev30_cont015"]["per_step_return"] - 1)
c4 = {"per_step_policy_10s": res["dev10_last"]["per_step_return"], "per_step_policy_30s": res["dev30_last"]["per_step_return"],
      "per_step_cont_10s": res["dev10_cont015"]["per_step_return"], "per_step_cont_30s": res["dev30_cont015"]["per_step_return"],
      "rel_diff_policy": d_pol, "rel_diff_continuous": d_con, "FLAG": bool(d_pol > 0.10 and d_con <= 0.10)}
nom_pol = max(res["nom30_last"]["total"], res["nom30_best"]["total"]); nom_con = res["nom30_cont015"]["total"]
c5 = {"policy_last": res["nom30_last"]["total"], "policy_best": res["nom30_best"]["total"],
      "continuous_010": res["nom30_cont010"]["total"], "continuous_015": nom_con, "continuous_020": res["nom30_cont020"]["total"],
      "policy_beats_continuous_by_5pct": bool(nom_pol > nom_con + 0.05 * abs(nom_con))}
repro = abs(res["dev30_last"]["dev_return_per_patient_mean"] - last["mean"]) < 1e-3 * abs(last["mean"]) + 1e-6
flags = [k for k, c in (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4)) if c["FLAG"]]
if c5["policy_beats_continuous_by_5pct"]:
    verdict = "LEARNING WORKS: dev shortfall is generalisation from one parameter set (finding); resume runs unchanged"
elif flags:
    verdict = f"FAULT {flags}: fix that cause (recorded) before further training"
else:
    verdict = "NO FAULT: tuned continuous DBS is close to optimal for the pre-registered reward (finding); resume runs unchanged"
print(f"\nC1 reward scale   r/step {c1['reward_per_step_mean']:.3f} (sd {c1['reward_per_step_sd']:.3f}); critic Q {c1['critic_Q_mean']:.1f} vs "
      f"implied {implied:.1f} (ratio {ratio:.2f})  FLAG {c1['FLAG']}")
print(f"C2 observations   non-finite {c2['non_finite']}, constant {c2['constant_inputs']}, beta history at clip max "
      f"{c2['beta_history_share_at_clip_max']:.2f}  FLAG {c2['FLAG']}")
print(f"C3 action limits  policy mean a {pol['mean_action']:.3f}, sd {pol['within_episode_sd']:.3f}, at 0/1 {pol['share_at_0']:.2f}/"
      f"{pol['share_at_1']:.2f}; buffer |u|=1 {c3['buffer_share_u_at_limit']:.2f}  FLAG {c3['FLAG']}")
print(f"C4 episode length per step 10 s vs 30 s: policy {c4['per_step_policy_10s']:.3f} / {c4['per_step_policy_30s']:.3f}, "
      f"continuous {c4['per_step_cont_10s']:.3f} / {c4['per_step_cont_30s']:.3f}  FLAG {c4['FLAG']}")
print(f"C5 training world policy last {c5['policy_last']:.1f}, best {c5['policy_best']:.1f}; continuous 0.10 {c5['continuous_010']:.1f}, "
      f"0.15 {nom_con:.1f}, 0.20 {c5['continuous_020']:.1f}")
print(f"dev reproduction of training-log value: {repro}")
print(f"VERDICT: {verdict}")
pv.write_json(R / "results/phase6/metrics/rl_checks_nominal.json",
              {"seed": SEED, "final": last, "best": best, "runs": res, "C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5,
               "dev_reproduced": bool(repro), "flags": flags, "verdict": verdict,
               "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=SEED, params={}, extra={"step": "6.2b"},
                                                  require_clean=not DEV)})
