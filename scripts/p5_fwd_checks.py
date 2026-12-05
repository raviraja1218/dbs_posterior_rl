"""Phase 5 forward checks (Execution Plan): definitions written to CHANGE_LOG before the run.

F1 learning signal (needed in Phase 6): "Train a tiny RL agent for 10,000 steps on the mean-field environment. Its reward
   must rise above random actions." TD3 (src/dbsrl/rl/td3.py), actor/critics 2 x 64, gamma 0.99, lr 3e-4, batch 256,
   exploration noise 0.2 (u-space), 1,000 random warm-up transitions, one update per transition; mean-field environment
   (Holgado, pd = 1, frozen reward lambda 0.5 mu 0.1), 16 environments x 100-step episodes, 10,000 transitions in total
   (torch seed 1000, numpy 1001, episode seeds 9,970,000+). Evaluation: 32 episodes (seed 9,980,000), deterministic
   policy vs uniform random actions on the same seeds; PASS if the agent's mean return is higher, paired Wilcoxon
   one-sided p < 0.05. Continuous A 0.15 reported for reference.
F2 environment from posterior samples and from a test summary (needed in Phases 6-7), spiking environment in its own
   subprocess: (a) 5 dev patients x 8 posterior samples (posteriors_dev.npz samples_phys_off), networks 9,990,000+,
   episode seed 9,991,000, 20 steps; (b) the first test patient: parameters = posterior mean (unit) mapped to physical,
   context = its 20-number summary (posterior_summaries.npz, OFF), observation dim 33, network 9,992,000, 20 steps.
   PASS if both run, no failed episode, all observations and rewards finite. (a) also repeats the Phase 4 forward check
   "sample parameter sets from 5 dev posteriors and run the simulator".
F3 sealed truth files unchanged (SHA-256 vs results/phase2/logs/sealing.txt; hashed, never loaded).
Output: results/phase5/metrics/forward_checks.json
"""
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
PART = "--part" in sys.argv
R = pv.ROOT
TMP = pathlib.Path("/tmp/p5_fwd"); TMP.mkdir(exist_ok=True)
DEVCFG = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]


def f2():
    from dbsrl.cohort.prior import Prior
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}                 # calibration >= 1 s fills the 10-step history
    n = 5 if DEV else 20
    P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
    th = P["samples_phys_off"][:5 if not DEV else 2, :8].reshape(-1, 10).astype(np.float32)
    be = SpikingBackend(); be.set_network_seeds(9_990_000 + np.arange(len(th)))
    env = BatchedDBSEnv(be, th, DEVCFG, 12.0, episode_steps=n, **KW); o, _ = env.reset(9_991_000); fin = bool(np.isfinite(o).all())
    for k in range(n):
        o, r, te, tr, inf = env.step(np.full(len(th), 0.15)); fin &= bool(np.isfinite(o).all() and np.isfinite(r).all())
    a = {"envs": len(th), "failed": int(inf["failed"].sum()), "finite": fin}
    Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
    C = np.load(R / "data/p3_features/cohort_features.npz"); tid = str(C["test_ids"][0])
    v = Z["vectors"][keys.index(f"{tid}_OFF")].astype(np.float32)
    phys = Prior().from_unit(np.clip(v[None, :10], 0, 1)).astype(np.float32)
    be2 = SpikingBackend(); be2.set_network_seeds([9_992_000])
    env2 = BatchedDBSEnv(be2, phys, DEVCFG, 12.0, episode_steps=n, context=v[None, :], **KW); o, _ = env2.reset(9_993_000)
    fin2 = bool(np.isfinite(o).all()) and o.shape[1] == 33
    for k in range(n):
        o, r, te, tr, inf2 = env2.step(np.array([0.15])); fin2 &= bool(np.isfinite(o).all() and np.isfinite(r).all())
    b = {"test_patient": tid, "obs_dim": int(o.shape[1]), "failed": int(inf2["failed"].sum()), "finite": fin2}
    (TMP / "f2.json").write_text(json.dumps({"a": a, "b": b}))


if PART:
    try:
        f2()
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
from scipy.stats import wilcoxon  # noqa: E402
import torch  # noqa: E402
from dbsrl.control.env_core import BatchedDBSEnv  # noqa: E402
from dbsrl.control.env_meanfield import MeanFieldBackend  # noqa: E402
from dbsrl.rl.td3 import TD3, ReplayBuffer  # noqa: E402

# ---------------- F1
SIG = json.loads((R / "results/phase5/metrics/env_meanfield.json").read_text())["sigma_ref_meanfield"]
NE, TS, NTOT, WARM, NEVAL = (4, 10, 200, 40, 6) if DEV else (16, 100, 10_000, 1_000, 32)
be = MeanFieldBackend(); dev = "cuda" if torch.cuda.is_available() else "cpu"
agent = TD3(13, hidden=(64, 64), seed=1000, device=dev); buf = ReplayBuffer(13, NTOT, dev); rng = np.random.default_rng(1001)
env = BatchedDBSEnv(be, be.default_params(NE, pd=1.0), DEVCFG, SIG, episode_steps=TS, lam=0.5, mu=0.1)
t0 = time.time(); done = 0; ep = 0; o, _ = env.reset(9_970_000); curve = []; ep_ret = np.zeros(NE)
while done < NTOT:
    u = rng.uniform(-1, 1, NE) if done < WARM else np.clip(agent.act_u(o) + rng.normal(0, 0.2, NE), -1, 1)
    o2, r, term, trunc, inf = env.step(TD3.to_action(u)); ep_ret += r
    buf.add_batch(o, u[:, None], r[:, None], o2, term[:, None].astype(np.float32)); done += NE
    if done >= WARM:
        for _ in range(NE):
            agent.update(buf, min(256, buf.n), rng)
    o = o2
    if trunc[0]:
        curve.append(float(ep_ret.mean())); ep_ret[:] = 0; ep += 1; o, _ = env.reset(9_970_000 + ep)
t_train = time.time() - t0


def evaluate(policy):
    e = BatchedDBSEnv(be, be.default_params(NEVAL, pd=1.0), DEVCFG, SIG, episode_steps=TS, lam=0.5, mu=0.1)
    ob, _ = e.reset(9_980_000); R_ = np.zeros(NEVAL); g = np.random.default_rng(1002)
    for k in range(TS):
        ob, r, *_ = e.step(policy(ob, g)); R_ += r
    return R_


r_agent = evaluate(lambda ob, g: TD3.to_action(agent.act_u(ob)))
r_rand = evaluate(lambda ob, g: g.uniform(0, 1, NEVAL))
r_cont = evaluate(lambda ob, g: np.full(NEVAL, 0.15))
p_f1 = float(wilcoxon(r_agent, r_rand, alternative="greater").pvalue) if NEVAL > 5 else float("nan")
F1 = bool(r_agent.mean() > r_rand.mean() and (p_f1 < 0.05 or DEV))
print(f"F1 tiny TD3, {NTOT} steps on the mean-field environment ({t_train:.0f} s): mean return agent {r_agent.mean():.2f}, "
      f"random {r_rand.mean():.2f}, continuous 0.15 {r_cont.mean():.2f}; Wilcoxon agent > random p {p_f1:.2g} -> {'PASS' if F1 else 'FAIL'}")
print("   training episode returns: " + ", ".join(f"{c:.1f}" for c in curve))

# ---------------- F2
(TMP / "f2.json").unlink(missing_ok=True)
cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part"] + (["--dev"] if DEV else [])
rc = 1
for att in (1, 2, 3):
    rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
    if rc == 0:
        break
f2r = json.loads((TMP / "f2.json").read_text()) if (TMP / "f2.json").exists() else {}
F2 = bool(rc == 0 and f2r and f2r["a"]["failed"] == 0 and f2r["a"]["finite"] and f2r["b"]["failed"] == 0 and f2r["b"]["finite"]
          and f2r["b"]["obs_dim"] == 33)
print(f"F2 spiking environment from posterior samples {f2r.get('a')} and from a test summary {f2r.get('b')} -> {'PASS' if F2 else 'FAIL'}")

# ---------------- F3
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        ref[m.group(2)] = m.group(1)
F3 = bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items())
print(f"F3 sealed files unchanged ({len(ref)} files): {'PASS' if F3 else 'FAIL'}")
PASS = F1 and F2 and F3
pv.write_json(R / "results/phase5/metrics/forward_checks.json", {
    "F1": {"steps": NTOT, "train_s": t_train, "agent_mean": float(r_agent.mean()), "random_mean": float(r_rand.mean()),
           "continuous_0.15_mean": float(r_cont.mean()), "p": p_f1, "training_curve": curve, "PASS": F1},
    "F2": {**f2r, "returncode": rc, "PASS": F2}, "F3": {"files": len(ref), "PASS": F3}, "PASS": PASS,
    "provenance": pv.provenance_record("configs/phase5_reward.yaml" if (R / "configs/phase5_reward.yaml").exists() else
                                       "configs/phase1_sim.yaml", seed=1000, params={}, extra={"step": "5 forward"},
                                       require_clean=not DEV)})
print("PHASE 5 FORWARD CHECKS PASS" if PASS else "PHASE 5 FORWARD CHECKS FAIL")
