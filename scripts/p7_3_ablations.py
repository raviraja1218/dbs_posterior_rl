"""Step 7.3: ablations with the frozen policies on all 150 test patients (true parameters, spiking world).

Definitions (CHANGE_LOG, written before the run):
  episodes   5 per patient and controller-seed (fixed for the compute budget), 30 s; networks 52,000,000 + 20 x patient
             + episode for episode 0-4 = the SAME network instances as 7.1's episodes 0-4, so every ablation is paired
             with the main condition on the same networks ("main" = 7.1 episodes 0-4 of the same controller and seed).
             Episode seeds 54,100,000 + batch. Batches <= 512, one ablation per batch, one per subprocess (resumable).
  controllers posterior-conditioned RL (3 seeds) in every simulated ablation; nominal RL (3 seeds) where its inputs or
             world change; continuous DBS where its world changes (noise/artifact).
  A1 no_aperiodic   the two aperiodic observation inputs (exponent, offset change) fixed at their mean in the
             posterior-conditioned seed-2000 dev training buffer (data/p6_runs) -> post_cond, nominal.
  A2 no_posterior   post_cond's 20-number summary replaced by the mean of the 50 dev OFF summaries -> post_cond.
  A3 shrunken       post_cond's summary with every log-SD + log(0.5) (posterior SDs halved; overconfident) -> post_cond.
  A4 lambda         returns of all controllers recomputed from the 7.1 episodes (20 per patient) with the energy weight
             at each pre-registered ablation value (configs/phase5_reward.yaml lambda_ablation) instead of 0.5; policies
             unchanged (no new simulation).
  A5 noise_artifact device pink and white noise SD and stimulation-artifact amplitude doubled (configs/phase1_sim.yaml
             device x 2) -> post_cond, nominal, continuous.
  A6 latency_25ms, latency_50ms  each new amplitude takes effect 25 or 50 ms into the 100 ms step (the previous
             amplitude holds until then) -> post_cond, nominal.
  A7 band_power_only the sensing a band-power-only device allows: post_cond's summary from the locked band-power-only
             estimator (results/phase3/models/npe_bp.pt, 1,000 samples from the patient's band-power features
             test_BP_off; torch seed 3300) and the aperiodic inputs fixed as in A1 -> post_cond.
  metric     per patient: mean return (and beta reduction vs 7.1 no stimulation, energy); delta = ablation - main,
             paired per patient (RL pooled over seeds); median and 95 % bootstrap CI (10,000). Descriptive (7.5 reports).
  target     (plan) every ablation run on all test patients with the frozen policies.
Outputs: results/phase7/tables/ablations.csv, results/phase7/figures/ablations.{pdf,png}, results/phase7/metrics/ablations.json;
runs in data/p7_ablations/."""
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
N_EP, T, MAXB = (1, 5, 8) if DEV else (5, 300, 512)
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
OUT = pathlib.Path("/tmp/p7_3_dev") if DEV else R / "data/p7_ablations"; OUT.mkdir(parents=True, exist_ok=True)
RES = R / "results/phase7"
RUNS = R / ("tmp_dev_p6" if DEV else "data/p6_runs")
PT = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz")
PIDS = [str(p) for p in PT["patient_id"]][:3 if DEV else None]
Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
SUMM = np.stack([Z["vectors"][keys.index(f"{p}_OFF")] for p in PIDS]).astype(np.float32)
DEVS = np.stack([Z["vectors"][i] for i, k in enumerate(keys) if k.endswith("_OFF") and k.split("_")[0] in
                 [str(x) for x in np.load(R / "data/p2_cohort/dev/cohort_dev.npz")["patient_id"]]]).astype(np.float32)
CONT = {"controller": "continuous", "A": float(yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]
                                               ["continuous"]["A"])}
ABL = {"no_aperiodic": ["post_cond", "nominal"], "no_posterior": ["post_cond"], "shrunken": ["post_cond"],
       "noise_artifact": ["post_cond", "nominal", "continuous"], "latency_25ms": ["post_cond", "nominal"],
       "latency_50ms": ["post_cond", "nominal"], "band_power_only": ["post_cond"]}
JOBS = []                                                          # (ablation, controller, seed, patient, episode)
for ab, cs in ABL.items():
    for c in cs:
        for s in ([None] if c == "continuous" else SEEDS):
            JOBS += [(ab, c, s, p, e) for p in range(len(PIDS)) for e in range(N_EP)]
BATCHES = []
for ab in ABL:
    J = [j for j in JOBS if j[0] == ab]
    BATCHES += [J[i:i + MAXB] for i in range(0, len(J), MAXB)]


def aperiodic_means():
    z = np.load(RUNS / "post_cond/seed2000/buffer.npz"); n = int(z["n"])
    return z["o"][:n, 10:12].mean(0).astype(np.float32)


def bp_summaries():
    f = OUT / "bp_summaries.npz"
    if not f.exists():
        import torch
        import dbsrl.inference  # noqa: F401
        C = np.load(R / "data/p3_features/cohort_features.npz"); ids = [str(i) for i in C["test_ids"]]
        x = torch.tensor(C["test_BP_off"][[ids.index(p) for p in PIDS]], dtype=torch.float32)
        M = torch.load(R / "results/phase3/models/npe_bp.pt", map_location="cpu", weights_only=False)
        torch.manual_seed(3300)
        u = M["posterior"].sample_batched((1000,), x=x, show_progress_bars=False).cpu().numpy().transpose(1, 0, 2)
        np.savez(f, vectors=np.concatenate([u.mean(1), np.log(u.std(1))], 1).astype(np.float32), patient_id=np.array(PIDS))
    return np.load(f)["vectors"]


def run_batch(b):
    import jax
    import torch
    import torch.nn as nn
    from dbsrl.control.baselines import BaselineBank
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp

    J = BATCHES[b]; ab = J[0][0]; n = len(J); J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    lat = {"latency_25ms": 25, "latency_50ms": 50}.get(ab, 0)

    class LatencyBackend(SpikingBackend):
        """Evaluation-only wrapper: the previous amplitude holds for the first `lat` ms of each step."""
        prev = None

        def run(self, state, params, amp_uA, key, n_ms):
            amp = np.broadcast_to(np.asarray(amp_uA, np.float32), (len(params),)).copy()
            if lat == 0 or n_ms != 100 or self.prev is None:
                self.prev = amp; return super().run(state, params, amp, key, n_ms)
            st, l1, ok1 = super().run(state, params, self.prev, key, lat)
            st, l2, ok2 = super().run(st, params, amp, jax.random.fold_in(key, 1), n_ms - lat)
            self.prev = amp
            return st, np.concatenate([l1, l2], 1), ok1 & ok2

    TH = np.array(truths(), np.float32)
    dev = dict(yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"])
    if ab == "noise_artifact":
        for k in ("pink_sd", "white_sd", "artifact_amp"):
            dev[k] = 2 * dev[k]
    ctx = SUMM[[p for *_, p, _ in J]].copy()
    if ab == "no_posterior":
        ctx[:] = DEVS.mean(0)
    elif ab == "shrunken":
        ctx[:, 10:] += np.log(0.5)
    elif ab == "band_power_only":
        ctx = bp_summaries()[[p for *_, p, _ in J]]
    fix_ap = ab in ("no_aperiodic", "band_power_only"); apm = aperiodic_means() if fix_ap else None
    be = LatencyBackend(); be.set_network_seeds([52_000_000 + 20 * p + e for *_, p, e in J])
    env = BatchedDBSEnv(be, TH[[p for *_, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, context=ctx, **KW)
    o, _ = env.reset(54_100_000 + b)
    bank = BaselineBank([CONT if c == "continuous" else {"controller": "continuous", "A": 0.0} for _, c, *_ in J]); bank.reset(env)
    groups = {}
    for i, (_, c, s, p, _) in enumerate(J):
        if c != "continuous":
            groups.setdefault((c, s), []).append(i)
    actors = []
    for (c, s), idx in groups.items():
        ck = torch.load(R / "results/phase6/models" / c / f"seed{s}" / "final.pt", map_location="cpu", weights_only=False)
        a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
        actors.append((a, np.array(idx), ck["obs_dim"]))
    ret = np.zeros(B); At = np.zeros((B, T), np.float32); PBt = np.zeros((B, T), np.float32)
    for k in range(T):
        act = bank.act(env)
        ob = o.copy()
        if fix_ap:
            ob[:, 10:12] = apm
        with torch.no_grad():
            for a, idx, w in actors:
                act[idx] = (a(torch.as_tensor(ob[idx, :w])).numpy()[:, 0] + 1) / 2
        o, r, te, tr, inf = env.step(act); ret += r; At[:, k] = inf["action"]; PBt[:, k] = inf["pb"]
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array([[str(x) for x in j] for j in J[:n]]), ret=ret[:n],
             energy=(At[:n] ** 2).mean(1), pb=PBt[:n].mean(1), failed=env.failed[:n])


TRUTH = pathlib.Path("/tmp/p7_1_mock_truth.json") if DEV else R / "data/p2_cohort/test_SEALED/truth_SEALED.json"


def truths():
    NAMES = [str(n) for n in PT["param_names"]]
    by = {r["patient_id"]: r for r in json.loads(TRUTH.read_text())["patients"]}
    return [[by[p]["theta_off"][n] for n in NAMES] for p in PIDS]


if "--batch" in sys.argv:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
if not DEV and not (RES / "logs/unsealing.txt").exists():
    sys.exit("step 7.1 unsealing log missing")
rw = yaml.safe_load((R / "configs/phase5_reward.yaml").read_text())
LAMS = [float(x) for x in rw.get("lambda_ablation", [0.25, 0.5, 1.0] if DEV else []) if abs(float(x) - 0.5) > 1e-9]
if not LAMS:
    sys.exit("lambda_ablation not found in configs/phase5_reward.yaml")
bp_summaries()
print(f"{len(PIDS)} test patients; simulated ablations {list(ABL)} ({len(JOBS):,} episodes, {len(BATCHES)} batches); "
      f"lambda ablation {LAMS} from the 7.1 episodes", flush=True)
t0 = time.time()
for b in range(len(BATCHES)):
    f = OUT / f"batch_{b:03d}.npz"
    for att in (1, 2, 3):
        if f.exists():
            break
        rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--batch", str(b)]
                            + (["--dev"] if DEV else []), env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc:
            print(f"  batch {b + 1}/{len(BATCHES)}: attempt {att} ended with return code {rc}", flush=True)
    if not f.exists():
        sys.exit(f"batch {b} failed 3 times (resumable: rerun)")
    print(f"  batch {b + 1}/{len(BATCHES)} ({BATCHES[b][0][0]}) done, {(time.time() - t0) / 60:.0f} min", flush=True)

import pandas as pd  # noqa: E402
raw = pd.read_parquet(RES / "raw/test_episodes.parquet") if (RES / "raw/test_episodes.parquet").exists() else \
    pd.read_csv(RES / "raw/test_episodes.csv.gz")
raw["seed"] = raw["seed"].astype(int)
main5 = raw[raw["episode"] < N_EP]
none_pb = raw[raw["controller"] == "none"].groupby("patient_id")["mean_pb"].mean().to_dict()
recs = []
for b in range(len(BATCHES)):
    z = np.load(OUT / f"batch_{b:03d}.npz"); zj, zr, ze, zp = z["jobs"], z["ret"], z["energy"], z["pb"]
    for i, (ab, c, s, p, e) in enumerate(zj):
        recs.append({"ablation": ab, "controller": c, "seed": -1 if s == "None" else int(s), "patient_id": PIDS[int(p)],
                     "episode": int(e), "return": float(zr[i]), "energy": float(ze[i]), "mean_pb": float(zp[i])})
A = pd.DataFrame(recs)
rows = []
rng = np.random.default_rng(3300); summ = {}
for ab, cs in ABL.items():
    for c in cs:
        a = A[(A.ablation == ab) & (A.controller == c)].groupby("patient_id")[["return", "energy", "mean_pb"]].mean()
        m = main5[main5.controller == c].groupby("patient_id")[["return", "energy", "mean_pb"]].mean()
        for pid in a.index:
            rows.append({"ablation": ab, "controller": c, "patient_id": pid, "return_ablation": a.loc[pid, "return"],
                         "return_main": m.loc[pid, "return"], "delta": a.loc[pid, "return"] - m.loc[pid, "return"],
                         "beta_reduction_ablation": 1 - a.loc[pid, "mean_pb"] / none_pb[pid],
                         "beta_reduction_main": 1 - m.loc[pid, "mean_pb"] / none_pb[pid],
                         "energy_ablation": a.loc[pid, "energy"], "energy_main": m.loc[pid, "energy"]})
for lam in LAMS:
    raw[f"ret_{lam}"] = raw["beta_term"] + (lam / 0.5) * raw["energy_term"] + raw["smooth_term"]
    for c in ["continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]:
        g = raw[raw.controller == c].groupby("patient_id")[[f"ret_{lam}", "return"]].mean()
        for pid in g.index:
            rows.append({"ablation": f"lambda_{lam}", "controller": c, "patient_id": pid, "return_ablation": g.loc[pid, f"ret_{lam}"],
                         "return_main": g.loc[pid, "return"], "delta": g.loc[pid, f"ret_{lam}"] - g.loc[pid, "return"]})
with open(RES / "tables/ablations.csv", "w", newline="") as fh:
    flds = ["ablation", "controller", "patient_id", "return_ablation", "return_main", "delta", "beta_reduction_ablation",
            "beta_reduction_main", "energy_ablation", "energy_main"]
    w = csv.DictWriter(fh, fieldnames=flds); w.writeheader(); w.writerows(rows)
R_ = pd.DataFrame(rows)
print("\nAblation - main (paired per patient; RL pooled over seeds; median [95 % bootstrap CI]):")
for (ab, c), g in R_.groupby(["ablation", "controller"], sort=False):
    d = g["delta"].to_numpy(float); bs = np.median(d[rng.integers(0, len(d), (10_000, len(d)))], 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    summ[f"{ab}|{c}"] = {"median_delta": float(np.median(d)), "ci95": [float(lo), float(hi)], "n": len(d),
                         "mean_return_ablation": float(g["return_ablation"].mean())}
    if not ab.startswith("lambda"):
        print(f"  {ab:<16} {c:<11} {np.median(d):+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  (return {g['return_ablation'].mean():.1f}, n {len(d)})")
for lam in LAMS:
    g = R_[R_.ablation == f"lambda_{lam}"].pivot(index="patient_id", columns="controller", values="return_ablation")
    d = (g["post_cond"] - g["continuous"]).to_numpy(); dn = (g["post_cond"] - g["nominal"]).to_numpy()
    summ[f"lambda_{lam}|post_cond_minus_continuous"] = {"median": float(np.median(d)), "post_cond_better": int((d > 0).sum())}
    summ[f"lambda_{lam}|post_cond_minus_nominal"] = {"median": float(np.median(dn)), "post_cond_better": int((dn > 0).sum())}
    print(f"  lambda {lam}: post_cond - continuous median {np.median(d):+.2f} (better {int((d > 0).sum())}/{len(d)}); "
          f"post_cond - nominal {np.median(dn):+.2f} (better {int((dn > 0).sum())}/{len(dn)})")
complete = all(summ[f"{ab}|{c}"]["n"] == len(PIDS) for ab, cs in ABL.items() for c in cs)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
items = [(k, v) for k, v in summ.items() if "|" in k and not k.startswith("lambda")]
fig, ax = plt.subplots(figsize=(3.5, 0.28 * len(items) + 0.8))
for i, (k, v) in enumerate(items[::-1]):
    col = "#e6550d" if k.endswith("post_cond") else "#6b6b6b"
    ax.errorbar(v["median_delta"], i, xerr=[[v["median_delta"] - v["ci95"][0]], [v["ci95"][1] - v["median_delta"]]],
                fmt="o", ms=3, color=col, lw=0.9, capsize=1.5)
ax.axvline(0, color="black", lw=0.6)
ax.set_yticks(range(len(items))); ax.set_yticklabels([k.replace("|", " · ").replace("_", " ") for k, _ in items[::-1]])
ax.set_xlabel("Return change vs main condition (median, 95% CI)")
ax.set_title(f"Ablations ({len(PIDS)} test patients)")
(RES / "figures").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/ablations.{ext}")
fail = int(sum(np.load(OUT / f"batch_{b:03d}.npz")["failed"].sum() for b in range(len(BATCHES))))
PASS = complete
pv.write_json(RES / "metrics/ablations.json", {"ablations": ABL, "lambda": LAMS, "episodes_per_patient": N_EP, "summary": summ,
              "failed_episodes": fail, "complete": complete, "PASS": PASS,
              "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=3300, params={}, extra={"step": "7.3"},
                                                 require_clean=not DEV)})
print(f"\nfailed episodes: {fail}")
print("STEP 7.3 PASS (every ablation run on all test patients)" if PASS else "STEP 7.3 FAIL")
