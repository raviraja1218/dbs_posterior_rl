"""Step 7.2: robustness (H4). Fit the Pavlides mean-field model to each test patient, run every controller in that
fitted mean-field world, and compute the performance drop.

Definitions (CHANGE_LOG, written before the run; PREREGISTRATION H4 governs):
  fit       exactly the step 5.1b procedure (pre-specified in Phase 1 for H4): src/dbsrl/evaluation/meanfield_fit.
            fit_spec(pavlides_spec(PavlidesModel()), target, seed) with its locked defaults (NC 256, R 10, K 3, 20 s,
            5 finals x 5 fresh draws); target = quicklook.six_features of the patient's clean OFF LFP
            (test_SEALED/clean_SEALED.npz, unsealed at 7.1; the 5.1b signal type). Fit seed 60,000 + patient index
            (JAX keys 60,000,000+). Fit FAILURE (5.1b rule C1): any non-finite error on the fresh draws -> listed and
            excluded from H4. Descriptive: fits within tolerance (max normalised error <= 1).
  world     the fitted Pavlides model with the Phase 5 DBS gain (configs/phase5_pavlides_dbs.yaml, 0.7396), its LFP
            multiplied by the fitted output scale (the fit's own scaling, so the signal is in spiking-LFP units), the
            frozen environment, device layer (spiking sigma_ref 12.0), reward and observation; DBS amplitude a x 300.
            An evaluation-only backend adapts the model to the environment interface (no locked code changed).
  protocol  as 7.1: every controller (no stimulation, continuous, single, dual, PI, nominal, prior_rand, post_cond
            with the patient's OFF summary, post_rand), 20 episodes x 30 s per patient (RL per seed, 3 seeds); episode
            seeds 53,100,000 + batch; batches of <= 512, one per subprocess (resumable).
  H4        drop = return in the spiking world (7.1 per-patient mean) - return in the fitted mean-field world, per
            patient and controller. H4 (tested in 7.5): posterior-conditioned drop smaller than nominal drop
            (paired Wilcoxon, alpha 0.05); prior- and posterior-randomised drops descriptive.
  target    (plan) all patients fitted (failures listed); performance drop per controller computed.
Outputs: results/phase7/tables/robustness_H4.csv, results/phase7/figures/robustness.{pdf,png},
results/phase7/metrics/robustness_H4.json; fits and runs in data/p7_h4/."""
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
N_EP, T, MAXB = (1, 5, 8) if DEV else (20, 300, 512)
FITKW = dict(NC=8, R=1, K=1, T_ms=3000) if DEV else {}
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
OUT = pathlib.Path("/tmp/p7_2_dev") if DEV else R / "data/p7_h4"; OUT.mkdir(parents=True, exist_ok=True)
RES = R / "results/phase7"
PT = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz")
PIDS = [str(p) for p in PT["patient_id"]][:3 if DEV else None]
Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
SUMM = np.stack([Z["vectors"][keys.index(f"{p}_OFF")] for p in PIDS]).astype(np.float32)
CFG = yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]
BASE = {"none": {"controller": "continuous", "A": 0.0}}
for c in ("continuous", "single", "dual", "pi"):
    BASE[c] = {k: v for k, v in CFG[c].items() if k in ("controller", "A", "p_lo", "p_hi", "rho", "kp", "ki", "cap")}
CTRL = [(b, None) for b in BASE] + [(p, s) for p in ("nominal", "prior_rand", "post_cond", "post_rand") for s in SEEDS]
ORDER = ["none", "continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]


def find_gain():
    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in ("dbs_gain", "gain", "pavlides_dbs_gain", "g_star") and isinstance(v, (int, float)):
                    return float(v)
                r = walk(v)
                if r is not None:
                    return r
        return None
    for f in ("configs/phase5_pavlides_dbs.yaml", "configs/phase5_reward.yaml"):
        if (R / f).exists():
            g = walk(yaml.safe_load((R / f).read_text()))
            if g is not None:
                return g, f
    if DEV:
        return 0.7396, "(dev default)"
    sys.exit("Pavlides DBS gain not found in configs/phase5_pavlides_dbs.yaml or phase5_reward.yaml")


def targets_lfp():
    if DEV:                                                      # staging only: dev patients' clean LFP as stand-ins
        D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
        return [np.asarray(D["lfp_off"][i % len(D["lfp_off"])], np.float64) for i in range(len(PIDS))]
    C = np.load(R / "data/p2_cohort/test_SEALED/clean_SEALED.npz", allow_pickle=True)
    ids = [str(p) for p in C["patient_id"]]
    return [np.asarray(C["lfp_off"][ids.index(p)], np.float64) for p in PIDS]


def part_fits():
    import dbsrl.evaluation.meanfield_fit as mff
    from dbsrl.evaluation import quicklook as q
    from dbsrl.simulator.meanfield_pavlides import PavlidesModel
    spec = mff.pavlides_spec(PavlidesModel()); L = targets_lfp()
    for i, pid in enumerate(PIDS):
        f = OUT / f"fit_{pid}.json"
        if f.exists():
            continue
        t0 = time.time(); target = q.six_features(L[i])
        r = mff.fit_spec(spec, target, seed=60_000 + i, **FITKW)
        r.update(patient_id=pid, target={k: (None if v is None else float(v)) for k, v in target.items()}, seed=60_000 + i,
                 wall_s=time.time() - t0)
        f.write_text(json.dumps(r))
        print(f"    fit {i + 1}/{len(PIDS)} {pid}: max normalised error {r['max_normalised_error']:.2f} "
              f"(within tolerance {r['fitted']}), {r['wall_s']:.0f} s", flush=True)


def fits():
    out = {}
    for pid in PIDS:
        r = json.loads((OUT / f"fit_{pid}.json").read_text())
        r["failure"] = not bool(np.isfinite(r["fresh_errors"]).all())
        out[pid] = r
    return out


def run_batch(b, JOBS, OK):
    import jax
    import jax.numpy as jnp
    import torch
    import torch.nn as nn
    import dbsrl.evaluation.meanfield_fit as mff
    from dbsrl.control.baselines import BaselineBank
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.rl.td3 import mlp
    from dbsrl.simulator.meanfield_pavlides import PV_NAMES, PavlidesModel

    class PavlidesBackend:
        """Evaluation-only adapter of the fitted Pavlides model to the environment's backend interface."""

        def __init__(self, scale):
            self.pm = PavlidesModel(); self.dt = self.pm.dt; self.scale = np.asarray(scale, np.float64)

        @staticmethod
        def key(seed, k):
            return jax.random.fold_in(jax.random.PRNGKey(seed), k)

        def init(self, params):
            return self.pm._init(jnp.asarray(params))

        def run(self, state, params, amp_uA, key, n_ms):
            st, lfp = self.pm.run(np.asarray(params, np.float32), n_ms, key, dbs_amp=np.asarray(amp_uA, np.float32),
                                  dbs_freq=130.0, state=state)
            lfp = np.asarray(lfp, np.float64) * self.scale[:, None]
            return st, lfp, np.isfinite(lfp).all(1)

    F = fits(); gain, _ = find_gain()
    spec = mff.pavlides_spec(PavlidesModel())
    J = JOBS[b * MAXB:(b + 1) * MAXB]; n = len(J); J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    Zf = np.array([F[PIDS[p]]["params_z"] for _, p, _ in J])
    P = spec.decode(Zf).astype(np.float32); P[:, list(PV_NAMES).index("dbs_gain")] = gain
    scale = np.exp(Zf[:, spec.scale_idx])
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    env = BatchedDBSEnv(PavlidesBackend(scale), P, dev, 12.0, episode_steps=T, lam=0.5, mu=0.1,
                        context=SUMM[[p for _, p, _ in J]], **KW)
    o, _ = env.reset(53_100_000 + b)
    bank = BaselineBank([BASE[CTRL[c][0]] if CTRL[c][1] is None else BASE["none"] for c, _, _ in J]); bank.reset(env)
    groups = {}
    for i, (c, p, _) in enumerate(J):
        nm, s = CTRL[c]
        if s is not None:
            f = (RES / "models/post_rand" / f"seed{s}" / PIDS[p] / "final.pt" if nm == "post_rand"
                 else R / "results/phase6/models" / nm / f"seed{s}" / "final.pt")
            groups.setdefault(str(f), [[], 33 if nm == "post_cond" else 13])[0].append(i)
    actors = []
    for f, (idx, w) in groups.items():
        ck = torch.load(f, map_location="cpu", weights_only=False)
        a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
        actors.append((a, np.array(idx), w))
    ret = np.zeros(B); At = np.zeros((B, T), np.float32); PBt = np.zeros((B, T), np.float32)
    for k in range(T):
        act = bank.act(env)
        with torch.no_grad():
            for a, idx, w in actors:
                act[idx] = (a(torch.as_tensor(o[idx, :w])).numpy()[:, 0] + 1) / 2
        o, r, te, tr, inf = env.step(act); ret += r; At[:, k] = inf["action"]; PBt[:, k] = inf["pb"]
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n]), ret=ret[:n], a=At[:n], pb=PBt[:n],
             failed=env.failed[:n], clip=env.clip_count[:n])


def jobs_for(F):
    ok = [p for p, pid in enumerate(PIDS) if not F[pid]["failure"]]
    return [(c, p, e) for c in range(len(CTRL)) for p in ok for e in range(N_EP)], ok


if "--part" in sys.argv:
    try:
        part = sys.argv[sys.argv.index("--part") + 1]
        if part == "fits":
            part_fits()
        else:
            J_, ok_ = jobs_for(fits()); run_batch(int(part), J_, ok_)
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
if not DEV and not (RES / "logs/unsealing.txt").exists():
    sys.exit("step 7.1 unsealing log missing: run 7.1 first")
gain, gsrc = find_gain()
print(f"Pavlides DBS gain {gain} ({gsrc}); {len(PIDS)} test patients", flush=True)


def sub(args):
    for att in (1, 2, 3):
        rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part"] + args +
                            (["--dev"] if DEV else []), env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
        if rc == 0:
            return
        print(f"    {args}: attempt {att} ended with return code {rc}", flush=True)
    sys.exit(f"{args} failed 3 times (resumable: rerun)")


t0 = time.time()
while sum((OUT / f"fit_{p}.json").exists() for p in PIDS) < len(PIDS):
    print(f"  fitting ({sum((OUT / f'fit_{p}.json').exists() for p in PIDS)}/{len(PIDS)} done) ...", flush=True)
    sub(["fits"])
F = fits()
fail = [p for p in PIDS if F[p]["failure"]]
print(f"  fits: {len(PIDS) - len(fail)}/{len(PIDS)} usable; failures {fail or 'none'}; within tolerance "
      f"{sum(F[p]['fitted'] for p in PIDS)}/{len(PIDS)}; {(time.time() - t0) / 60:.0f} min", flush=True)
JOBS, OKP = jobs_for(F); NB = int(np.ceil(len(JOBS) / MAXB))
for b in range(NB):
    if not (OUT / f"batch_{b:03d}.npz").exists():
        sub([str(b)])
    if (b + 1) % 10 == 0 or b + 1 == NB:
        print(f"  mean-field batch {b + 1}/{NB} done, {(time.time() - t0) / 60:.0f} min", flush=True)

RET = np.full((len(CTRL), len(PIDS), N_EP), np.nan); ACT = {}
FAILED = 0
for b in range(NB):
    z = np.load(OUT / f"batch_{b:03d}.npz")
    zj, zr, za = z["jobs"], z["ret"], z["a"]                      # read each array once (z[key] re-reads the file)
    for i, (c, p, e) in enumerate(zj):
        RET[c, p, e] = zr[i]; ACT[(c, p, e)] = za[i].copy()
    FAILED += int(z["failed"].sum())
sp = {(r["controller"], r["patient_id"]): float(r["mean_return"])
      for r in csv.DictReader(open(RES / "tables/test_scores_per_patient.csv")) if r["seed"] in ("", "all")}
rows = []
for nm in ORDER:
    cs = [c for c, (n_, _) in enumerate(CTRL) if n_ == nm]
    for p, pid in enumerate(PIDS):
        if F[pid]["failure"]:
            rows.append({"controller": nm, "patient_id": pid, "fit_failure": True, "fit_within_tolerance": F[pid]["fitted"],
                         "spiking_return": sp[(nm, pid)], "meanfield_return": "", "drop": ""})
            continue
        mf = float(np.mean([RET[c, p].mean() for c in cs]))
        en = float(np.mean([ACT[(c, p, e)] ** 2 for c in cs for e in range(N_EP)]))
        rows.append({"controller": nm, "patient_id": pid, "fit_failure": False, "fit_within_tolerance": F[pid]["fitted"],
                     "spiking_return": sp[(nm, pid)], "meanfield_return": mf, "drop": sp[(nm, pid)] - mf, "meanfield_energy": en})
(RES / "tables").mkdir(parents=True, exist_ok=True)
with open(RES / "tables/robustness_H4.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["controller", "patient_id", "fit_failure", "fit_within_tolerance", "spiking_return",
                                       "meanfield_return", "drop", "meanfield_energy"]); w.writeheader(); w.writerows(rows)
complete = not np.isnan(RET[:, OKP]).any()
rng = np.random.default_rng(3200); summ = {}
print(f"\nDrop = spiking return - fitted mean-field return ({len(OKP)} patients; descriptive, test in 7.5):")
print(f"  {'controller':<11} {'spiking':>8} {'mean-field':>10} {'median drop':>11} {'95% CI':>18}")
for nm in ORDER:
    d = np.array([r["drop"] for r in rows if r["controller"] == nm and not r["fit_failure"]], float)
    bs = np.median(d[rng.integers(0, len(d), (10_000, len(d)))], 1); lo, hi = np.percentile(bs, [2.5, 97.5])
    summ[nm] = {"median_drop": float(np.median(d)), "ci95": [float(lo), float(hi)], "n": len(d),
                "mean_spiking": float(np.mean([r["spiking_return"] for r in rows if r["controller"] == nm and not r["fit_failure"]])),
                "mean_meanfield": float(np.mean([r["meanfield_return"] for r in rows if r["controller"] == nm and not r["fit_failure"]]))}
    print(f"  {nm:<11} {summ[nm]['mean_spiking']:8.1f} {summ[nm]['mean_meanfield']:10.1f} {summ[nm]['median_drop']:11.2f} "
          f"[{lo:7.2f}, {hi:7.2f}]")
dpc = {r["patient_id"]: r["drop"] for r in rows if r["controller"] == "post_cond" and not r["fit_failure"]}
dnm = {r["patient_id"]: r["drop"] for r in rows if r["controller"] == "nominal" and not r["fit_failure"]}
diff = np.array([dpc[p] - dnm[p] for p in dpc])
print(f"  post_cond drop - nominal drop: median {np.median(diff):+.2f}, post_cond smaller in {int((diff < 0).sum())}/{len(diff)} "
      f"(H4 test in 7.5)")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
LBL = {"none": "No\nstimulation", "continuous": "Continuous", "single": "Single\nthreshold", "dual": "Dual\nthreshold", "pi": "PI",
       "nominal": "Nominal\nRL", "prior_rand": "Prior-rand.\nRL", "post_rand": "Post.-rand.\nRL", "post_cond": "Post.-cond.\nRL"}
fig, ax = plt.subplots(figsize=(7.2, 2.6))
for i, nm in enumerate(ORDER):
    s_ = summ[nm]
    ax.bar(i, s_["median_drop"], color="#e6550d" if nm == "post_cond" else "#9e9e9e", width=0.6)
    ax.errorbar(i, s_["median_drop"], yerr=[[s_["median_drop"] - s_["ci95"][0]], [s_["ci95"][1] - s_["median_drop"]]],
                color="black", lw=0.9, capsize=2)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LBL[n] for n in ORDER])
ax.set_ylabel("Drop: spiking - mean-field return")
ax.set_title(f"Robustness to model mismatch (fitted Pavlides world; {len(OKP)} test patients; median, 95% bootstrap CI)")
(RES / "figures").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/robustness.{ext}")
PASS = complete and len(fail) < len(PIDS)
pv.write_json(RES / "metrics/robustness_H4.json",
              {"gain": gain, "gain_source": gsrc, "fits_usable": len(PIDS) - len(fail), "fit_failures": fail,
               "fits_within_tolerance": int(sum(F[p]["fitted"] for p in PIDS)), "episodes_failed": FAILED,
               "summary": summ, "post_cond_minus_nominal_drop": {"median": float(np.median(diff)), "post_cond_smaller": int((diff < 0).sum()),
                                                                  "n": len(diff)},
               "complete": complete, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=3200, params={}, extra={"step": "7.2"},
                                                  require_clean=not DEV)})
print(f"\nfailed episodes in the mean-field world: {FAILED}")
print("STEP 7.2 PASS (all patients fitted, failures listed; drop per controller computed)" if PASS else "STEP 7.2 FAIL")
