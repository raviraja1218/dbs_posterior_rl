"""Step 7.4: sensitivity (H3). Total-order Sobol indices of the posterior-conditioned policy's return per parameter,
and the identifiability x control-relevance map.

Definitions (CHANGE_LOG, written before the run; PREREGISTRATION H3 and Sec. 7 govern):
  design    SALib Saltelli/Sobol' sampling (SALib.sample.sobol, calc_second_order False, N = 512, seed 3400) over the 10
            prior-v2 parameters in the unit cube (uniform; the prior's own space) -> 512 x 12 = 6,144 parameter sets,
            mapped to physical units with Prior.from_unit.
  world     spiking simulator, the frozen environment and reward; one 30 s episode per parameter set and controller;
            a new network per set (seeds 55,000,000 + set index, the same for every controller); episode seeds
            55,100,000 + batch; batches <= 512, one per subprocess (resumable).
  input     a synthetic parameter set has no recording, so the posterior-conditioned policy receives a "typical
            posterior" summary: means = the set's own unit-space values, log-SDs = the median test-patient OFF
            posterior log-SD per parameter (Phase 4). Recorded as an approximation (limitation).
  output Y  posterior-conditioned RL: the mean return over its 3 seeds per set (the H3 endpoint); continuous DBS
            (input-free) as a reference.
  indices   SALib.analyze.sobol (calc_second_order False, 1,000 bootstrap resamples, 95 % CI, seed 3400): S1, ST.
            Episode noise (one 30 s episode per set) adds about var(episode) / Var(Y) to every ST; this floor is
            estimated from the 7.1 within-patient episode variance and reported (descriptive).
  H3        control-relevant = ST >= 0.1 (point estimate) for the posterior-conditioned policy; H3 holds if <= 4 parameters
            are control-relevant AND the control-relevant set differs from the identifiable set (H1, step 4.4:
            mean dev shrinkage > 0.5; identical on test, 7.1).
  map       x = mean OFF shrinkage (dev, H1 statistic), y = ST with 95 % CI, one labelled point per parameter, lines at
            x = 0.5 and y = 0.1 (four quadrants) -> Fig 5.
Outputs: results/phase7/tables/sobol_H3.csv, results/phase7/figures/identifiability_relevance_map.{pdf,png},
results/phase7/metrics/sobol_H3.json; runs in data/p7_sobol/."""
import csv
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

DEV = "--dev" in sys.argv
R = pv.ROOT
SEEDS = [2000] if DEV else [2000, 2001, 2002]
NS, T, MAXB = (8, 5, 64) if DEV else (512, 300, 512)
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
OUT = pathlib.Path("/tmp/p7_4_dev") if DEV else R / "data/p7_sobol"; OUT.mkdir(parents=True, exist_ok=True)
RES = R / "results/phase7"
PT = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz")
NAMES = [str(n) for n in PT["param_names"]]
PROBLEM = {"num_vars": len(NAMES), "names": NAMES, "bounds": [[0.0, 1.0]] * len(NAMES)}


def design():
    f = OUT / "design.npz"
    if not f.exists():
        from SALib.sample import sobol as ss
        X = ss.sample(PROBLEM, NS, calc_second_order=False, seed=3400)
        Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
        tid = [str(p) for p in PT["patient_id"]]
        logsd = np.median(np.stack([Z["vectors"][keys.index(f"{p}_OFF")][10:] for p in tid]), 0)
        np.savez(f, X=X, logsd=logsd)
    d = np.load(f)
    return d["X"], d["logsd"]


CTRL = [("post_cond", s) for s in SEEDS] + [("continuous", None)]


def jobs():
    X, _ = design()
    return [(c, i) for c in range(len(CTRL)) for i in range(len(X))]


def run_batch(b):
    import torch
    import torch.nn as nn
    from dbsrl.cohort.prior import Prior
    from dbsrl.control.baselines import BaselineBank
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp
    X, logsd = design(); JB = jobs()
    J = JB[b * MAXB:(b + 1) * MAXB]; n = len(J); J = J + [J[k % n] for k in range(MAXB - n)]; B = len(J)
    U = X[[i for _, i in J]].astype(np.float32)
    TH = Prior().from_unit(U.astype(np.float64)).astype(np.float32)
    ctx = np.concatenate([U, np.repeat(logsd[None].astype(np.float32), B, 0)], 1)
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    A_c = float(yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]["continuous"]["A"])
    be = SpikingBackend(); be.set_network_seeds([55_000_000 + i for _, i in J])
    env = BatchedDBSEnv(be, TH, dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, context=ctx, **KW)
    o, _ = env.reset(55_100_000 + b)
    bank = BaselineBank([{"controller": "continuous", "A": A_c if CTRL[c][0] == "continuous" else 0.0} for c, _ in J]); bank.reset(env)
    actors = []
    for c, (nm, s) in enumerate(CTRL):
        idx = np.array([k for k, (cc, _) in enumerate(J) if cc == c])
        if nm == "post_cond" and len(idx):
            ck = torch.load(R / "results/phase6/models/post_cond" / f"seed{s}" / "final.pt", map_location="cpu", weights_only=False)
            a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
            actors.append((a, idx))
    ret = np.zeros(B)
    for k in range(T):
        act = bank.act(env)
        with torch.no_grad():
            for a, idx in actors:
                act[idx] = (a(torch.as_tensor(o[idx])).numpy()[:, 0] + 1) / 2
        o, r, te, tr, inf = env.step(act); ret += r
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n]), ret=ret[:n], failed=env.failed[:n])


if "--batch" in sys.argv:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
X, logsd = design(); JB = jobs(); NB = int(np.ceil(len(JB) / MAXB))
print(f"Sobol design: N {NS}, {len(X)} parameter sets x {len(CTRL)} controller runs = {len(JB):,} episodes in {NB} batches", flush=True)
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
    print(f"  batch {b + 1}/{NB} done, {(time.time() - t0) / 60:.0f} min", flush=True)
Y = np.full((len(CTRL), len(X)), np.nan); FAILED = 0
for b in range(NB):
    z = np.load(OUT / f"batch_{b:03d}.npz"); zj, zr = z["jobs"], z["ret"]
    for k, (c, i) in enumerate(zj):
        Y[c, i] = zr[k]
    FAILED += int(z["failed"].sum())
complete = not np.isnan(Y).any()
from SALib.analyze import sobol as sa  # noqa: E402
y_pc = Y[:len(SEEDS)].mean(0); y_ct = Y[-1]
Spc = sa.analyze(PROBLEM, y_pc, calc_second_order=False, num_resamples=1000, conf_level=0.95, seed=3400)
Sct = sa.analyze(PROBLEM, y_ct, calc_second_order=False, num_resamples=1000, conf_level=0.95, seed=3400)
h1 = {r["parameter"]: r for r in json.loads((R / "results/corrections/h1_prereg_statistic.json").read_text())["rows"]}
idt = json.loads((RES / "metrics/test_eval.json").read_text())["H1_test"]["rows"] if (RES / "metrics/test_eval.json").exists() else []
idt = {r["parameter"]: r["identifiable_test"] for r in idt}
rows = []
for j, nm in enumerate(NAMES):
    rows.append({"parameter": nm, "ST": float(Spc["ST"][j]), "ST_ci95_halfwidth": float(Spc["ST_conf"][j]),
                 "S1": float(Spc["S1"][j]), "S1_ci95_halfwidth": float(Spc["S1_conf"][j]),
                 "ST_continuous": float(Sct["ST"][j]), "ST_continuous_ci95_halfwidth": float(Sct["ST_conf"][j]),
                 "control_relevant": bool(Spc["ST"][j] >= 0.1), "mean_shrinkage_dev": float(h1[nm]["mean_shrinkage"]),
                 "identifiable_dev": bool(h1[nm]["identifiable_prereg"]), "identifiable_test": idt.get(nm, "")})
with open(RES / "tables/sobol_H3.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rel = {r["parameter"] for r in rows if r["control_relevant"]}; ide = {r["parameter"] for r in rows if r["identifiable_dev"]}
H3 = len(rel) <= 4 and rel != ide
import pandas as pd  # noqa: E402
rawf = RES / "raw/test_episodes.parquet"
raw = pd.read_parquet(rawf) if rawf.exists() else pd.read_csv(RES / "raw/test_episodes.csv.gz")
ep_var = float(raw[raw.controller == "post_cond"].groupby(["patient_id", "seed"])["return"].var().mean())
noise_floor = ep_var / len(SEEDS) / float(np.var(y_pc))           # episode noise / Var(Y): added to every ST (Jansen)
print(f"episode-noise floor of ST (7.1 within-patient episode variance / {len(SEEDS)} seeds / Var(Y)): {noise_floor:.3f}")
print(f"\nTotal-order Sobol indices of the return ({len(X)} sets; post_cond pooled over {len(SEEDS)} seeds; 95 % CI half-width):")
print(f"  {'parameter':<11} {'ST post_cond':>13} {'S1':>7} {'ST continuous':>14} {'shrinkage':>10} {'relevant':>9} {'identifiable':>12}")
for r in sorted(rows, key=lambda r: -r["ST"]):
    print(f"  {r['parameter']:<11} {r['ST']:7.3f} ±{r['ST_ci95_halfwidth']:.3f} {r['S1']:7.3f} {r['ST_continuous']:8.3f} ±{r['ST_continuous_ci95_halfwidth']:.3f}"
          f" {r['mean_shrinkage_dev']:10.3f} {str(r['control_relevant']):>9} {str(r['identifiable_dev']):>12}")
print(f"  control-relevant (ST >= 0.1): {sorted(rel)}; identifiable: {sorted(ide)}; overlap {sorted(rel & ide)}")
print(f"  H3 (<= 4 control-relevant and the set differs from the identifiable set): {'HOLDS' if H3 else 'DOES NOT HOLD'}")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.axvline(0.5, color="#9e9e9e", lw=0.7, ls="--"); ax.axhline(0.1, color="#9e9e9e", lw=0.7, ls="--")
for r in rows:
    col = "#e6550d" if r["control_relevant"] else "#4d4d4d"
    ax.errorbar(r["mean_shrinkage_dev"], r["ST"], yerr=r["ST_ci95_halfwidth"], fmt="o", ms=3.5, color=col, lw=0.8, capsize=1.5)
    ax.annotate(r["parameter"], (r["mean_shrinkage_dev"], r["ST"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
ax.set_xlim(-0.02, 1.05); ax.set_ylim(min(-0.02, min(r["ST"] - r["ST_ci95_halfwidth"] for r in rows) - 0.02),
                                       max(0.3, max(r["ST"] + r["ST_ci95_halfwidth"] for r in rows) + 0.05))
ax.set_xlabel("Identifiability (posterior shrinkage)"); ax.set_ylabel("Control relevance (total-order Sobol index)")
ax.set_title("Identifiability x control relevance")
(RES / "figures").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/identifiability_relevance_map.{ext}")
PASS = complete and all(np.isfinite(r["ST"]) and np.isfinite(r["ST_ci95_halfwidth"]) for r in rows)
pv.write_json(RES / "metrics/sobol_H3.json", {"N": NS, "sets": len(X), "controllers": [f"{c}/{s}" for c, s in CTRL],
              "rows": rows, "control_relevant": sorted(rel), "identifiable": sorted(ide), "H3_holds": H3,
              "failed_episodes": FAILED, "noise_floor_ST": noise_floor, "input_approximation": "typical posterior: means = set values, log-SD = median test",
              "complete": complete, "PASS": PASS,
              "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=3400, params={}, extra={"step": "7.4"},
                                                 require_clean=not DEV)})
print(f"\nfailed episodes: {FAILED}")
print("STEP 7.4 PASS (Sobol indices with CIs for every parameter; map drawn)" if PASS else "STEP 7.4 FAIL")
