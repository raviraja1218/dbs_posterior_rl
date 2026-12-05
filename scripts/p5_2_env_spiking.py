"""Step 5.2: closed-loop environment on the locked spiking simulator, vectorized.

Each test runs in its own subprocess (standing rule since step 2.2), so a jaxlib crash is recorded as a crash of that
test instead of ending the script. Inside a test, ONE process runs many consecutive 100 ms chunks and several resets:
that is exactly the pattern RL needs, so these tests decide whether the in-process environment can be used.
Definitions (CHANGE_LOG step 5.2, written before the run):
  sigma_ref    locked device.sigma_ref = 12.0 (spiking proxy)
  patients     dev patients' true OFF parameters (cohort_dev.npz), cycled; network seeds new per episode
               (9,100,000 + episode index), episode seeds 9,200,000+
  T1           determinism: batch 8, 20 steps, actions numpy 1010: same seed (incl. network seeds) identical twice in
               one process; different seed differs
  T2           reward terms logged separately and summing to the reward (|diff| < 1e-12)
  T3           1,024 random-action episodes (16 x 64, 100 steps = 10 s, actions U(-0.2, 1.2), numpy 1011): 0 crashes,
               0 failed (non-finite or |V| >= 200 mV) episodes, 0 non-finite observations or rewards
  T3b          descriptive: 128 episodes with parameters drawn from the whole prior v2 (numpy 1012) -> failure rate
               (prior-randomized RL terminates failed episodes; recorded, not a gate)
  T4           descriptive: continuous stimulation (a = 1) vs none, 64 dev patients, same seeds: median Pb ratio
               (Phase 1: -71% beta at 130 Hz)
  speed        PREREGISTRATION 5.2: >= 20 environment steps per second aggregate; measured at batch 64, 128, 256, 512
               (20 steps after a warm-up step; JIT excluded); PASS if the best batch size reaches 20
Target (plan): same tests as 5.1 pass; step speed meets the RL budget.
Outputs: results/phase5/logs/env_tests_spiking.txt, results/phase5/metrics/env_speed.json, results/phase5/metrics/env_spiking.json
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
R = pv.ROOT
SIG = 12.0
NB, BS, T = (1, 2, 3) if DEV else (16, 64, 100)
KW = dict(burn_s=0.1, calib_s=0.2) if DEV else {}
SPEED_B = (2, 4) if DEV else (64, 128, 256, 512)
TMP = pathlib.Path("/tmp/p5_2"); TMP.mkdir(exist_ok=True)


def setup():
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); th = D["theta_off"].astype(np.float32)
    be = SpikingBackend()

    def make(B, params, net_seeds, T_=T):
        be.set_network_seeds(net_seeds)
        return BatchedDBSEnv(be, params, dev, SIG, episode_steps=T_, lam=0.5, mu=0.1, **KW)
    return make, th


def part(name):
    make, th = setup(); out = {}
    pick = lambda B, off=0: th[(np.arange(B) + off) % len(th)]
    if name == "T1":
        acts = np.random.default_rng(1010).uniform(0, 1, (20 if not DEV else 3, 8 if not DEV else 2))
        B = acts.shape[1]; n = acts.shape[0]

        def ep(seed, nets):
            env = make(B, pick(B), nets, T_=n); o, _ = env.reset(seed); arr = [o]
            for k in range(n):
                o, r, te, tr, inf = env.step(acts[k]); arr += [o, r, *[inf["terms"][t] for t in ("beta", "energy", "smooth")]]
            return np.concatenate([np.ravel(x) for x in arr])
        nets = 9_100_000 + np.arange(B)
        a, b, c = ep(9_200_000, nets), ep(9_200_000, nets), ep(9_200_001, nets + 1000)
        out = {"same_identical": bool(np.array_equal(a, b)), "different_differs": bool(not np.array_equal(a, c))}
        out["PASS"] = out["same_identical"] and out["different_differs"]
    elif name == "T2":
        env = make(4, pick(4), 9_100_100 + np.arange(4)); env.reset(9_200_100); md = 0.0; fin = True
        rng = np.random.default_rng(1013)
        for k in range(T):
            o, r, te, tr, inf = env.step(rng.uniform(0, 1, 4)); tt = inf["terms"]
            md = max(md, float(np.abs(tt["beta"] + tt["energy"] + tt["smooth"] - r).max())); fin &= bool(np.isfinite(r).all())
        out = {"maxdiff": md, "PASS": md < 1e-12 and fin}
    elif name == "T3":
        arng = np.random.default_rng(1011); n_ep = n_fail = n_nf = clips = 0; t0 = time.time(); steps = 0
        for b in range(NB):
            nets = 9_100_200 + b * BS + np.arange(BS)
            env = make(BS, pick(BS, b * BS), nets); o, info = env.reset(9_201_000 + b); n_nf += int((~np.isfinite(o)).sum())
            for k in range(T):
                o, r, te, tr, inf = env.step(arng.uniform(-0.2, 1.2, BS)); steps += BS
                n_nf += int((~np.isfinite(o)).sum() + (~np.isfinite(r)).sum())
            n_fail += int(inf["failed"].sum()); clips += int(env.clip_count.sum()); n_ep += BS
            print(f"    T3 batch {b + 1}/{NB}: failed so far {n_fail}, {time.time() - t0:.0f} s", flush=True)
        out = {"episodes": n_ep, "failed": n_fail, "nonfinite": n_nf, "clip_events": clips,
               "steps_per_s": steps / (time.time() - t0),
               "PASS": n_ep >= (2 if DEV else 1000) and n_fail == 0 and n_nf == 0}
    elif name == "T3b":
        from dbsrl.cohort.prior import Prior
        B = 4 if DEV else 128
        prm = Prior().sample(B, np.random.default_rng(1012)).astype(np.float32)
        env = make(B, prm, 9_100_900 + np.arange(B)); env.reset(9_202_000)
        for k in range(T):
            o, r, te, tr, inf = env.step(np.random.default_rng(1014 + k).uniform(0, 1, B))
        out = {"episodes": B, "failed": int(inf["failed"].sum()), "failure_rate": float(inf["failed"].mean()), "PASS": True}
    elif name == "T4":
        B = 2 if DEV else 64; res = {}
        for a in (1.0, 0.0):
            env = make(B, pick(B), 9_101_000 + np.arange(B)); env.reset(9_203_000); P = []
            for k in range(T):
                _, _, _, _, inf = env.step(np.full(B, a)); P.append(inf["pb"])
            res[a] = np.mean(P, 0)
        from scipy.stats import wilcoxon
        out = {"median_pb_ratio": float(np.median(res[1.0] / res[0.0])),
               "wilcoxon_p": float(wilcoxon(res[1.0], res[0.0], alternative="less").pvalue) if B > 5 else None, "PASS": True}
    elif name.startswith("speed"):
        B = int(name[5:]); env = make(B, pick(B), 9_102_000 + np.arange(B), T_=25); env.reset(9_204_000)
        env.step(np.full(B, 0.5)); t0 = time.time(); n = 5 if DEV else 20
        for k in range(n):
            env.step(np.full(B, 0.5))
        out = {"batch": B, "steps_per_s": B * n / (time.time() - t0), "PASS": True}
    (TMP / f"{name}.json").write_text(json.dumps(out))


if __name__ == "__main__" and "--part" in sys.argv:
    try:
        part(sys.argv[sys.argv.index("--part") + 1])
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*5\.2\s*\|", l.strip())]
print("PREREGISTRATION row 5.2:", row[0] if row else "(none found)")
FLOOR = 20.0
log = [f"Step 5.2 environment tests, spiking backend ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", ""]
res = {}
for name in ["T1", "T2", "T3", "T3b", "T4"] + [f"speed{b}" for b in SPEED_B]:
    f = TMP / f"{name}.json"; f.unlink(missing_ok=True); t0 = time.time()
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part", name] + (["--dev"] if DEV else [])
    rc = subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
    r = json.loads(f.read_text()) if f.exists() else {"PASS": False}
    r.update(returncode=rc, crashed=rc != 0, wall_s=round(time.time() - t0, 1)); res[name] = r
    print(f"  {name}: rc {rc} ({'CRASH' if rc < 0 else 'ok' if rc == 0 else 'error'}), {r['wall_s']} s, {r}", flush=True)
ok = lambda n: res[n]["PASS"] and not res[n]["crashed"]
sp = {n: res[n].get("steps_per_s", 0.0) for n in res if n.startswith("speed")}
best = max(sp.values()) if sp else 0.0
SPEED = best >= FLOOR and all(not res[n]["crashed"] for n in sp)
crashes = sum(res[n]["crashed"] for n in res)
log += [f"T1 determinism: {res['T1']} -> {'PASS' if ok('T1') else 'FAIL'}",
        f"T2 reward terms: max diff {res['T2'].get('maxdiff')} -> {'PASS' if ok('T2') else 'FAIL'}",
        f"T3 {res['T3'].get('episodes')} random episodes x {T} steps (dev patients): failed {res['T3'].get('failed')}, "
        f"non-finite {res['T3'].get('nonfinite')}, clipping events {res['T3'].get('clip_events')}, process crash "
        f"{res['T3']['crashed']} -> {'PASS' if ok('T3') else 'FAIL'}",
        f"T3b (descriptive) prior draws: {res['T3b'].get('failed')}/{res['T3b'].get('episodes')} failed episodes",
        f"T4 (descriptive) median Pb ratio continuous/none: {res['T4'].get('median_pb_ratio')} (p {res['T4'].get('wilcoxon_p')})",
        "speed (env steps/s, aggregate): " + ", ".join(f"batch {res[n]['batch']}: {res[n]['steps_per_s']:.0f}" for n in sp if 'batch' in res[n]),
        f"speed target >= {FLOOR:g} steps/s (PREREGISTRATION 5.2): best {best:.0f} -> {'PASS' if SPEED else 'FAIL'}",
        f"process crashes (segfault etc.) across all tests: {crashes}"]
PASS = ok("T1") and ok("T2") and ok("T3") and SPEED and crashes == 0
log += ["", "STEP 5.2 PASS" if PASS else "STEP 5.2 FAIL"]
L = R / "results/phase5/logs"; M = R / "results/phase5/metrics"
(L / "env_tests_spiking.txt").write_text("\n".join(log) + "\n")
prov = pv.provenance_record("configs/phase1_sim.yaml", seed=1010, params={}, extra={"step": "5.2"}, require_clean=not DEV)
pv.write_json(M / "env_speed.json", {"floor_steps_per_s": FLOOR, "prereg_row": row[0] if row else None,
                                     "by_batch": {res[n]["batch"]: res[n]["steps_per_s"] for n in sp if "batch" in res[n]},
                                     "best": best, "PASS": SPEED, "provenance": prov})
pv.write_json(M / "env_spiking.json", {"tests": res, "crashes": crashes, "PASS": PASS, "provenance": prov})
print("\n".join(log[2:]))
