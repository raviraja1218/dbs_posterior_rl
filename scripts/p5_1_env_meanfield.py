"""Step 5.1: closed-loop environment on the Holgado mean-field model.

Definitions (CHANGE_LOG step 5.1, written before the run; src/dbsrl/control/*.py docstrings):
  sigma_ref (mean-field)  same definition as the locked spiking device.sigma_ref: median SD of the clean
                          Parkinsonian proxy (pd = 1), 5 runs x 10 s after 1 s burn-in, JAX keys 9,000,000-9,000,004
  T1 determinism          batch 16, 30 steps, random actions (numpy 1000): two resets with the same seed give
                          bit-identical observations, rewards and reward terms; a different seed gives different ones
  T2 reward terms         beta, energy and action-change terms logged separately for every step and summing to the
                          reward (|diff| < 1e-12); example episode written to logs/env_reward_terms_example.csv
  T3 robustness           1,024 random-action episodes (16 batches x 64, 100 steps = 10 s; actions U(-0.2, 1.2),
                          numpy 1001, so clipping is exercised; pd ~ U(0.5, 1.0), numpy 1002; seeds 9,001,000+):
                          0 crashes, 0 failed episodes, 0 non-finite observations or rewards
  T4 sanity (descriptive) continuous stimulation (a = 1) vs none (a = 0), same 64 seeds: median Pb ratio < 1
  speed (descriptive)     environment steps per second at batch 64
Target (plan): same seed gives identical episodes; reward terms logged separately; no crashes over 1,000 random episodes.
Outputs: results/phase5/logs/env_tests_meanfield.txt, results/phase5/logs/env_reward_terms_example.csv,
         results/phase5/metrics/env_meanfield.json
"""
import csv
import pathlib
import re
import sys
import time
import traceback

import jax
import numpy as np
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.control.env_core import BatchedDBSEnv  # noqa: E402
from dbsrl.control.env_meanfield import MeanFieldBackend  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
for key in ("5.1", "5.2", "5.5"):
    row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(rf"\|\s*{re.escape(key)}\s*\|", l.strip())]
    print(f"PREREGISTRATION row {key}:", row[0] if row else "(none found)")
dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
LAM, MU = 0.5, 0.1
NB, BS, T = (2, 8, 20) if DEV else (16, 64, 100)
be = MeanFieldBackend()
log = [f"Step 5.1 environment tests, mean-field (Holgado 2010) backend ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", ""]

# ---------------- sigma_ref for the mean-field proxy
p5 = be.default_params(5, pd=1.0)
_, lfp, _, _ = be.mf.run(p5, 11000, jax.random.PRNGKey(9_000_000))
sd = lfp[:, 1000:].std(1)
SIG = float(np.median(sd))
log += [f"sigma_ref (mean-field, median SD of clean PD proxy, 5 x 10 s): {SIG:.3f}  (per run {np.round(sd, 2).tolist()})", ""]

def make(B, params=None, T_=T):
    return BatchedDBSEnv(be, be.default_params(B, pd=1.0) if params is None else params, dev, SIG,
                         episode_steps=T_, lam=LAM, mu=MU)

# ---------------- T1 determinism
acts = np.random.default_rng(1000).uniform(0, 1, (30, 16))
def episode(seed):
    env = make(16, T_=30); o, _ = env.reset(seed); out = [o]
    for k in range(30):
        o, r, te, tr, inf = env.step(acts[k]); out += [o, r, *[inf["terms"][t] for t in ("beta", "energy", "smooth")]]
    return np.concatenate([np.ravel(x) for x in out])
e1, e2, e3 = episode(9_000_100), episode(9_000_100), episode(9_000_101)
T1 = bool(np.array_equal(e1, e2) and not np.array_equal(e1, e3))
log.append(f"T1 determinism: same seed identical {np.array_equal(e1, e2)}; different seed differs {not np.array_equal(e1, e3)} -> {'PASS' if T1 else 'FAIL'}")

# ---------------- T2 reward terms (example episode written out)
env = make(4); o, info = env.reset(9_000_200); rows = []; maxdiff = 0.0
rng = np.random.default_rng(1003)
for k in range(T):
    a = rng.uniform(0, 1, 4)
    o, r, te, tr, inf = env.step(a)
    tt = inf["terms"]; maxdiff = max(maxdiff, float(np.abs(tt["beta"] + tt["energy"] + tt["smooth"] - r).max()))
    for i in range(4):
        rows.append({"env": i, "step": k + 1, "action": a[i], "pb": inf["pb"][i], "r_beta": tt["beta"][i],
                     "r_energy": tt["energy"][i], "r_smooth": tt["smooth"][i], "reward": r[i]})
L = R / "results/phase5/logs"; L.mkdir(parents=True, exist_ok=True)
with open(L / "env_reward_terms_example.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
T2 = maxdiff < 1e-12 and all(np.isfinite([v for r_ in rows for v in r_.values()]))
log.append(f"T2 reward terms logged separately; max |beta+energy+smooth-reward| = {maxdiff:.2e} -> {'PASS' if T2 else 'FAIL'}")

# ---------------- T3 1,024 random episodes
pd_draw = np.random.default_rng(1002).uniform(0.5, 1.0, NB * BS)
arng = np.random.default_rng(1001)
n_ep = crashes = n_fail = n_nonfinite = 0; clips = 0; t0 = time.time(); steps = 0
for b in range(NB):
    try:
        prm = be.default_params(BS, pd=1.0); prm[:, 0] = pd_draw[b * BS:(b + 1) * BS]
        env = make(BS, prm); o, info = env.reset(9_001_000 + b)
        n_nonfinite += int((~np.isfinite(o)).sum())
        for k in range(T):
            o, r, te, tr, inf = env.step(arng.uniform(-0.2, 1.2, BS)); steps += BS
            n_nonfinite += int((~np.isfinite(o)).sum() + (~np.isfinite(r)).sum())
        n_fail += int(inf["failed"].sum()); clips += int(env.clip_count.sum()); n_ep += BS
    except Exception:                                                     # noqa: BLE001
        crashes += 1; log.append(traceback.format_exc())
sps = steps / (time.time() - t0)
T3 = n_ep >= (16 if DEV else 1000) and crashes == 0 and n_fail == 0 and n_nonfinite == 0
log.append(f"T3 random episodes: {n_ep} episodes x {T} steps; crashes {crashes}; failed {n_fail}; non-finite {n_nonfinite}; "
           f"clipping events {clips} -> {'PASS' if T3 else 'FAIL'}")

# ---------------- T4 sanity: continuous vs none
def mean_pb(a):
    env = make(BS); env.reset(9_002_000); P = []
    for k in range(T):
        _, _, _, _, inf = env.step(np.full(BS, a)); P.append(inf["pb"])
    return np.mean(P, 0)
on, off = mean_pb(1.0), mean_pb(0.0)
ratio = float(np.median(on / off)); pw = float(wilcoxon(on, off, alternative="less").pvalue)
log.append(f"T4 sanity (descriptive): median Pb ratio continuous/none {ratio:.3f} (Wilcoxon one-sided p {pw:.2g})")
log.append(f"speed (descriptive): {sps:.0f} environment steps per second at batch {BS} (mean-field, incl. observation)")
PASS = T1 and T2 and T3
log += ["", "STEP 5.1 PASS" if PASS else "STEP 5.1 FAIL"]
(L / "env_tests_meanfield.txt").write_text("\n".join(log) + "\n")
pv.write_json(R / "results/phase5/metrics/env_meanfield.json", {
    "sigma_ref_meanfield": SIG, "sigma_ref_runs": sd.tolist(), "T1": T1, "T2": T2, "T2_maxdiff": maxdiff, "T3": T3,
    "episodes": n_ep, "crashes": crashes, "failed": n_fail, "nonfinite": n_nonfinite, "clip_events": clips,
    "T4_median_pb_ratio": ratio, "T4_wilcoxon_p": pw, "steps_per_s_batch": [sps, BS], "lambda": LAM, "mu": MU,
    "episode_steps": T, "PASS": PASS,
    "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=1000, params={}, extra={"step": "5.1"}, require_clean=not DEV)})
print("\n".join(log[2:]))
