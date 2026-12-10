"""Step 7.1: unseal the test set (logged once), run all 8 controllers (+ no stimulation) on every test patient at
its TRUE parameters, 20 episodes each, and confirm H1 on test patients.

Definitions (CHANGE_LOG, written before the run; PREREGISTRATION Secs. 2 and 7 govern):
  unsealing  results/phase7/logs/unsealing.txt: UTC time and SHA-256 of both sealed files, checked against
             results/phase2/logs/sealing.txt BEFORE they are read; written once (a resumed run appends a line).
  world      each test patient's true OFF parameters (truth_SEALED.json), a new network per episode, 30 s (300 steps),
             frozen reward (lambda 0.5, mu 0.1). 20 episodes per patient and controller (RL: per seed, 3 seeds).
             Networks 52,000,000 + 20 x patient index + episode, the same for every controller (paired by network);
             episode seeds 52,100,000 + batch. Batches of <= 512 in their own subprocesses (resumable).
  controllers no stimulation; continuous, single, dual, PI (configs/phase5_baselines.yaml); nominal, prior_rand,
             post_cond (results/phase6/models/*/seed*/final.pt; post_cond receives the patient's OFF summary computed
             from its recording); post_rand (results/phase7/models/post_rand/seed*/<patient>/final.pt, step 7.0).
  primary    per patient: mean episode return over 20 episodes (x 3 seeds for RL) (PREREGISTRATION H2, Sec. 7).
  secondary  (Sec. 7, descriptive) beta reduction vs no stimulation; fraction of beta bursts > 400 ms (Pb above the
             patient's 75th percentile under no stimulation, Phase 6 definition); energy (mean a^2) relative to
             continuous; action smoothness (mean |delta a|); safety-limit hits; failed episodes. Thalamic relay error
             index: NOT computable in the locked simulator (the Kumaravelu network as implemented has no sensorimotor
             pulse input to the thalamic cells, which the Rubin-Terman error index needs; adding it would change the
             locked Phase 1 simulator) -> recorded deviation; the thalamic (TC) firing rate during the episode is
             reported instead, labelled as a substitute. TC spikes are read from the simulator's own per-ms population
             counts through an evaluation-only wrapper (identical simulation; locked code unchanged).
  H1 test    per parameter: shrinkage = 1 - posterior variance / (1/12) in unit space, MEAN over the 150 test patients
             (OFF), identifiable if > 0.5 (H1, step 4.4 correction); z-score and recovery error vs the unsealed truths.
             H1 holds if the named parameters (STN-GPe coupling g_stn_gpe and g_gpe_stn, cortical drive g_ctx_stn,
             dopamine loss pd) all have shrinkage > 0.5 and several (>= 2) of the others stay below 0.5.
  target     (plan) all 150 x 8 evaluations complete; per-patient averages saved; H1 confirmed (or not) on test.
Outputs: results/phase7/raw/test_episodes.parquet, results/phase7/tables/{test_scores_per_patient,identifiability_test}.csv,
results/phase7/metrics/test_eval.json; per-step traces in data/p7_test_eval/."""
import csv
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
SEEDS = [2000] if DEV else [2000, 2001, 2002]
N_EP, T, MAXB = (1, 5, 8) if DEV else (20, 300, 512)
KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
OUT = pathlib.Path("/tmp/p7_1_dev") if DEV else R / "data/p7_test_eval"; OUT.mkdir(parents=True, exist_ok=True)
RES = R / "results/phase7"
for d in ("raw", "tables", "metrics", "logs"):
    (RES / d).mkdir(parents=True, exist_ok=True)
SEAL = {"truth": "data/p2_cohort/test_SEALED/truth_SEALED.json", "clean": "data/p2_cohort/test_SEALED/clean_SEALED.npz"}
TRUTH = pathlib.Path("/tmp/p7_1_mock_truth.json") if DEV else R / SEAL["truth"]
PT = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz")
PIDS = [str(p) for p in PT["patient_id"]][:3 if DEV else None]
NAMES = [str(n) for n in PT["param_names"]]
Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
SUMM = np.stack([Z["vectors"][keys.index(f"{p}_OFF")] for p in PIDS]).astype(np.float32)
CFG = yaml.safe_load((R / "configs/phase5_baselines.yaml").read_text())["controllers"]
BASE = {"none": {"controller": "continuous", "A": 0.0}}
for c in ("continuous", "single", "dual", "pi"):
    BASE[c] = {k: v for k, v in CFG[c].items() if k in ("controller", "A", "p_lo", "p_hi", "rho", "kp", "ki", "cap")}
CTRL = [(b, None) for b in BASE] + [(p, s) for p in ("nominal", "prior_rand", "post_cond", "post_rand") for s in SEEDS]
JOBS = [(c, p, e) for c in range(len(CTRL)) for p in range(len(PIDS)) for e in range(N_EP)]
NB = int(np.ceil(len(JOBS) / MAXB))


def truths():
    t = json.loads(TRUTH.read_text())
    by = {r["patient_id"]: r for r in t["patients"]}
    return np.array([[by[p]["theta_off"][n] for n in NAMES] for p in PIDS], np.float32)


def actor_file(nm, s, pid):
    if nm == "post_rand":
        return RES / "models/post_rand" / f"seed{s}" / pid / "final.pt"
    return R / "results/phase6/models" / nm / f"seed{s}" / "final.pt"


def run_batch(b):
    import torch
    import torch.nn as nn
    from dbsrl.control.baselines import BaselineBank
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp
    from dbsrl.simulator import network as nw

    class CountingBackend(SpikingBackend):
        """Evaluation-only wrapper: the identical simulation call, also keeping the thalamic spike counts."""
        th = None

        def run(self, state, params, amp_uA, key, n_ms):
            st, counts, lfp, _ = self.net.run(state, self.inst, np.asarray(params, np.float32), n_ms, key,
                                              dbs_amp=np.asarray(amp_uA, np.float32), dbs_freq=130.0, noise=True)
            c = np.asarray(counts)[:, :, nw.POPS.index("th")].sum(1)
            self.th = c if self.th is None else self.th + c
            lfp = np.asarray(lfp, np.float64)
            ok = np.isfinite(lfp).all(1)
            for p in nw.POPS:
                V = np.asarray(st[p]["V"]); ok &= (np.isfinite(V) & (np.abs(V) < 200)).reshape(len(lfp), -1).all(1)
            return st, lfp, ok

    TH = truths()
    J = JOBS[b * MAXB:(b + 1) * MAXB]; n = len(J); J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = CountingBackend(); be.set_network_seeds([52_000_000 + 20 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, TH[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1,
                        context=SUMM[[p for _, p, _ in J]], **KW)
    o, _ = env.reset(52_100_000 + b); th0 = be.th.copy()
    bank = BaselineBank([BASE[CTRL[c][0]] if CTRL[c][1] is None else BASE["none"] for c, _, _ in J]); bank.reset(env)
    groups = {}
    for i, (c, p, _) in enumerate(J):
        nm, s = CTRL[c]
        if s is not None:
            groups.setdefault(str(actor_file(nm, s, PIDS[p])), [[], 33 if nm == "post_cond" else 13])[0].append(i)
    actors = []
    for f, (idx, w) in groups.items():
        ck = torch.load(f, map_location="cpu", weights_only=False)
        assert ck["obs_dim"] == w, f
        a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
        actors.append((a, np.array(idx), w))
    PBt = np.zeros((B, T), np.float32); At = np.zeros((B, T), np.float32)
    tot = {k: np.zeros(B) for k in ("total", "beta", "energy", "smooth")}
    for k in range(T):
        act = bank.act(env)
        with torch.no_grad():
            for a, idx, w in actors:
                act[idx] = (a(torch.as_tensor(o[idx, :w])).numpy()[:, 0] + 1) / 2
        o, r, te, tr, inf = env.step(act)
        PBt[:, k] = inf["pb"]; At[:, k] = inf["action"]
        for key in tot:
            tot[key] += inf["terms"][key]
    th_rate = (be.th - th0) / 10.0 / (T * 0.1)                     # 10 TC cells, spikes per cell per second
    np.savez(OUT / f"batch_{b:03d}.npz", jobs=np.array(J[:n]), pb=PBt[:n], a=At[:n], th_rate=th_rate[:n],
             clip=env.clip_count[:n], failed=env.failed[:n], **{f"r_{k}": v[:n] for k, v in tot.items()})


if "--batch" in sys.argv:
    try:
        run_batch(int(sys.argv[sys.argv.index("--batch") + 1]))
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6 if DEV else 7):                                 # staging copy has no Phase 6 lock
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
txt = (R / "PREREGISTRATION.md").read_text().splitlines()
for sec in (2, 7):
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

# ---------------- unsealing (logged once, checksums verified before reading)
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        ref[m.group(2)] = m.group(1)
now = {p: pv.sha256(R / p) for p in ref}
if not ref or any(now[p] != h for p, h in ref.items()):
    sys.exit("sealed files differ from results/phase2/logs/sealing.txt: STOP (nothing read)")
UL = RES / "logs/unsealing.txt"
stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
if not UL.exists():
    UL.write_text("Step 7.1 UNSEALING of the test set (PREREGISTRATION: opened once, at step 7.1).\n"
                  f"unsealed_utc {stamp}\ncommit {head}\n" + "".join(f"{h}  {p}  (matches sealing.txt)\n" for p, h in now.items()))
    print(f"UNSEALED at {stamp} UTC; checksums match sealing.txt ({len(ref)} files)", flush=True)
else:
    with open(UL, "a") as fh:
        fh.write(f"resumed {stamp}: checksums still match\n")
    print(f"resume: test set already unsealed ({UL.read_text().splitlines()[1]}); checksums still match", flush=True)
if DEV and not TRUTH.exists():                                     # staging only: mock truths = test posterior means
    from dbsrl.cohort.prior import Prior
    mu = Prior().from_unit(PT["samples_unit_off"][:len(PIDS)].mean(1))
    TRUTH.write_text(json.dumps({"patients": [{"patient_id": p, "theta_off": dict(zip(NAMES, map(float, mu[i])))}
                                              for i, p in enumerate(PIDS)]}))
TH = truths()
print(f"{len(PIDS)} test patients, {len(CTRL)} controller runs ({len(BASE)} baselines incl. no stimulation, 4 RL x {len(SEEDS)} seeds), "
      f"{N_EP} episodes each: {len(JOBS):,} episodes in {NB} batches", flush=True)

# ---------------- H1 on test patients
from dbsrl.cohort.prior import Prior  # noqa: E402
U = PT["samples_unit_off"][:len(PIDS)].astype(np.float64); tu = np.clip(Prior().to_unit(TH.astype(np.float64)), 0, 1)
sh = 1 - U.var(1) / (1 / 12); mu_, sd_ = U.mean(1), U.std(1)
zsc = (mu_ - tu) / sd_; err = np.abs(mu_ - tu)
dev_h1 = {r["parameter"]: r for r in json.loads((R / "results/corrections/h1_prereg_statistic.json").read_text())["rows"]}
rng = np.random.default_rng(3100); Bi = rng.integers(0, len(PIDS), size=(2000, len(PIDS)))
idr = []
for k, nm in enumerate(NAMES):
    lo, hi = np.percentile(sh[Bi, k].mean(1), [2.5, 97.5])
    idr.append({"parameter": nm, "mean_shrinkage_test": float(sh[:, k].mean()), "ci95_lo": float(lo), "ci95_hi": float(hi),
                "identifiable_test": bool(sh[:, k].mean() > 0.5), "identifiable_dev": bool(dev_h1[nm]["identifiable_prereg"]),
                "mean_z": float(zsc[:, k].mean()), "sd_z": float(zsc[:, k].std()), "median_abs_error_unit": float(np.median(err[:, k]))})
with open(RES / "tables/identifiability_test.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(idr[0])); w.writeheader(); w.writerows(idr)
named = ["g_stn_gpe", "g_gpe_stn", "g_ctx_stn", "pd"]
idt = {r["parameter"]: r["identifiable_test"] for r in idr}
H1 = all(idt[n] for n in named) and sum(not idt[n] for n in NAMES if n not in named) >= 2
print("H1 on test (mean shrinkage over patients, > 0.5):")
for r in sorted(idr, key=lambda r: -r["mean_shrinkage_test"]):
    print(f"  {r['parameter']:<11} {r['mean_shrinkage_test']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] identifiable {str(r['identifiable_test']):<5}"
          f" (dev {r['identifiable_dev']}); mean z {r['mean_z']:+.2f}; median |error| {r['median_abs_error_unit']:.3f}")
print(f"  H1 (named: STN-GPe coupling, cortical drive, dopamine loss > 0.5; >= 2 others < 0.5): {'HOLDS' if H1 else 'DOES NOT HOLD'}"
      f" [{', '.join(f'{n} {idt[n]}' for n in named)}]", flush=True)

# ---------------- evaluation batches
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
    if (b + 1) % 5 == 0 or b + 1 == NB:
        el = (time.time() - t0) / 60
        print(f"  batch {b + 1}/{NB} done, {el:.0f} min", flush=True)

C, NP_ = len(CTRL), len(PIDS)
PB = np.full((C, NP_, N_EP, T), np.nan, np.float32); A = np.full_like(PB, np.nan)
S = {k: np.full((C, NP_, N_EP), np.nan) for k in ("r_total", "r_beta", "r_energy", "r_smooth", "th_rate", "clip", "failed")}
for b in range(NB):
    z = np.load(OUT / f"batch_{b:03d}.npz")
    for i, (c, p, e) in enumerate(z["jobs"]):
        PB[c, p, e], A[c, p, e] = z["pb"][i], z["a"][i]
        for k in S:
            S[k][c, p, e] = z[k][i]
complete = not np.isnan(S["r_total"]).any()
thr = np.nanpercentile(PB[0].reshape(NP_, -1), 75, axis=1)


def burst_frac(x, t):
    long_ = tot = 0
    for ep in x:
        run = 0
        for v in np.append(ep > t, False):
            if v:
                run += 1
            elif run:
                tot += 1; long_ += run > 4; run = 0
    return long_ / tot if tot else 0.0


ep_rows = []
for c, (nm, s) in enumerate(CTRL):
    for p in range(NP_):
        for e in range(N_EP):
            a = A[c, p, e]
            ep_rows.append({"controller": nm, "seed": -1 if s is None else s, "patient_id": PIDS[p], "episode": e,
                            "return": S["r_total"][c, p, e], "beta_term": S["r_beta"][c, p, e], "energy_term": S["r_energy"][c, p, e],
                            "smooth_term": S["r_smooth"][c, p, e], "mean_pb": float(PB[c, p, e].mean()), "energy": float(np.mean(a ** 2)),
                            "mean_abs_action_change": float(np.abs(np.diff(a)).mean()), "safety_limit_hits": S["clip"][c, p, e],
                            "failed": S["failed"][c, p, e], "tc_rate_hz_substitute": S["th_rate"][c, p, e],
                            "frac_bursts_gt_400ms": burst_frac(PB[c, p, e][None], thr[p])})
import pandas as pd  # noqa: E402
df = pd.DataFrame(ep_rows)
try:
    df.to_parquet(RES / "raw/test_episodes.parquet", index=False); raw_name = "raw/test_episodes.parquet"
except ImportError:
    df.to_csv(RES / "raw/test_episodes.csv.gz", index=False); raw_name = "raw/test_episodes.csv.gz (pyarrow missing)"


def per_patient(cs, p):
    pbm = float(np.mean([PB[c, p].mean() for c in cs])); a = np.stack([A[c, p] for c in cs])
    en = float(np.mean(a ** 2)); enc = float(np.mean(A[1, p] ** 2))
    return {"mean_return": float(np.mean([S["r_total"][c, p].mean() for c in cs])), "mean_pb": pbm,
            "beta_reduction": 1 - pbm / float(PB[0, p].mean()), "energy": en, "energy_rel_continuous": en / enc,
            "mean_abs_action_change": float(np.abs(np.diff(a, axis=-1)).mean()),
            "frac_bursts_gt_400ms": float(np.mean([burst_frac(PB[c, p], thr[p]) for c in cs])),
            "safety_limit_hits": int(sum(np.nansum(S["clip"][c, p]) for c in cs)),
            "failed_episodes": int(sum(np.nansum(S["failed"][c, p]) for c in cs)),
            "tc_rate_hz_substitute": float(np.mean([S["th_rate"][c, p].mean() for c in cs]))}


rows = []
for c, (nm, s) in enumerate(CTRL):
    for p in range(NP_):
        rows.append({"controller": nm, "seed": "" if s is None else s, "patient_id": PIDS[p], **per_patient([c], p)})
ORDER = ["none", "continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]
for nm in ORDER[5:]:
    cs = [c for c, (n_, _) in enumerate(CTRL) if n_ == nm]
    for p in range(NP_):
        rows.append({"controller": nm, "seed": "all", "patient_id": PIDS[p], **per_patient(cs, p)})
with open(RES / "tables/test_scores_per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pooled = lambda nm: [r for r in rows if r["controller"] == nm and r["seed"] in ("", "all")]
summ = {}
print(f"\nTest scores ({NP_} patients x {N_EP} episodes x 30 s; RL pooled over {len(SEEDS)} seeds), descriptive (tests in 7.5):")
print(f"  {'controller':<11} {'return':>8} {'beta red.':>9} {'energy/cont':>11} {'|da|':>6} {'>400ms':>7} {'TC Hz*':>7} {'limit':>6} {'failed':>6}")
for nm in ORDER:
    rr = pooled(nm)
    s_ = {"n": len(rr), "mean_return": float(np.mean([r["mean_return"] for r in rr])),
          "median_return": float(np.median([r["mean_return"] for r in rr])),
          "median_beta_reduction": float(np.median([r["beta_reduction"] for r in rr])),
          "median_energy_rel_continuous": float(np.nanmedian([r["energy_rel_continuous"] for r in rr])),
          "median_abs_action_change": float(np.median([r["mean_abs_action_change"] for r in rr])),
          "median_frac_bursts_gt_400ms": float(np.median([r["frac_bursts_gt_400ms"] for r in rr])),
          "median_tc_rate_hz_substitute": float(np.median([r["tc_rate_hz_substitute"] for r in rr])),
          "safety_limit_hits": int(sum(r["safety_limit_hits"] for r in rr)), "failed_episodes": int(sum(r["failed_episodes"] for r in rr))}
    summ[nm] = s_
    print(f"  {nm:<11} {s_['mean_return']:8.1f} {100 * s_['median_beta_reduction']:8.1f}% {s_['median_energy_rel_continuous']:11.2f} "
          f"{s_['median_abs_action_change']:6.3f} {s_['median_frac_bursts_gt_400ms']:7.2f} {s_['median_tc_rate_hz_substitute']:7.1f} "
          f"{s_['safety_limit_hits']:6d} {s_['failed_episodes']:6d}")
print("  * TC firing rate: substitute for the thalamic relay error index (not computable in the locked simulator).")
counts_ok = all(summ[nm]["n"] == NP_ for nm in ORDER)
PASS = complete and counts_ok
pv.write_json(RES / "metrics/test_eval.json",
              {"unsealing_log": "results/phase7/logs/unsealing.txt", "patients": NP_, "episodes_per_patient": N_EP,
               "seeds": SEEDS, "controllers": [f"{n}" if s is None else f"{n}/seed{s}" for n, s in CTRL], "episodes": len(JOBS),
               "complete": complete, "summary": summ, "raw": raw_name,
               "H1_test": {"rows": idr, "holds": H1, "named": named},
               "deviation_thalamic_error_index": "not computable in the locked simulator; TC rate reported as a labelled substitute",
               "PASS": PASS, "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=3000, params={},
                                                                extra={"step": "7.1"}, require_clean=not DEV)})
print(f"\nraw episodes: {raw_name}; per-patient table: tables/test_scores_per_patient.csv")
print("STEP 7.1 PASS (all evaluations complete; per-patient averages saved; H1 on test recorded)" if PASS else "STEP 7.1 FAIL")
