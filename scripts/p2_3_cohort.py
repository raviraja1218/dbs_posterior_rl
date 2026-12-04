"""Step 2.3: virtual cohort of 200 patients x (OFF, ON-analogue), device layer, 50/150 split, sealed test truths.

Pre-declared design (CHANGE_LOG step 2.3, written before this run):
  draws        population distribution (configs/phase2_prior.yaml), rng seed 26; ON = same patient,
               pd_on = pd_off * U(0.3, 0.6) (Prior.sample_population)
  networks     patient slot i gets network seed 30000 + i; redraws take the next unused seed from 30200 up
  simulation   61 s per state, first 1 s discarded, noise on, sim key 31000 + round; OFF and ON of a patient
               share network and parameters except pd; each round runs in its own process (sim_worker.py)
  validity     a patient is valid when OFF and ON both pass the step 2.2 per-run checks: C1 (finite LFP,
               |V| < 200 mV) and C2 (every population rate in the step 2.2 physiological range). An invalid
               patient is redrawn (new parameters from the same rng stream, new network seed); every redraw is
               counted and listed; at most 10 rounds
  cohort       K1 all 200 valid within 10 rounds; K2 >= 30% of OFF recordings show a FOOOF beta peak (13-30 Hz,
  checks       step 2.2 settings); K3 mean OFF and mean ON log-spectra (1-100 Hz) inside the step 2.2 pilot
               5-95% envelope in >= 95% of bins
  device       recording.device_recording on the 60 s clean LFP, rng seed 40000 + i (OFF) and 40200 + i (ON);
               band-power stream (13-30 Hz, 1 s window, 2 Hz) stored
  split        rng seed 27 permutation: first 50 = development, remaining 150 = test
  sealing      test truths -> data/p2_cohort/test_SEALED/truth_SEALED.json (+ clean LFP clean_SEALED.npz),
               chmod 400, SHA-256 in results/phase2/logs/sealing.txt; never printed, never re-opened before 7.1
"""
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start

POPS = ("th", "stn", "gpe", "gpi", "d2", "d1", "rs", "fsi")
N_PAT, N_DEV, T, BURN = (8, 2, 3000, 1000) if DEV else (200, 50, 61000, 1000)
DRAW_SEED, SPLIT_SEED, NET_SEED0, REDRAW_SEED0, KEY_BASE = 26, 27, 30000, 30200, 31000
DEVNOISE_OFF0, DEVNOISE_ON0, MAX_ROUNDS = 40000, 40200, 10
DATA = pathlib.Path("/tmp/p2_3_dev/data") if DEV else pv.ROOT / "data/p2_cohort"
RES = pathlib.Path("/tmp/p2_3_dev/results") if DEV else pv.ROOT / "results/phase2"
TRUTH = DATA / "test_SEALED/truth_SEALED.json"
if TRUTH.exists():
    sys.exit(f"{TRUTH} already exists: the sealed cohort is never regenerated or overwritten")
JOBS = pathlib.Path("/tmp/p2_3_jobs"); JOBS.mkdir(exist_ok=True)

# physiological ranges: identical to step 2.2
REF = json.loads((pv.ROOT / "configs/phase1_reference_rates.json").read_text())["states"]
lo, hi = np.zeros(len(POPS)), np.zeros(len(POPS))
for i, p in enumerate(POPS):
    mh, mp = REF["healthy"][p]["mean"], REF["pd"][p]["mean"]
    lo[i], hi[i] = (0.0, 5.0) if max(mh, mp) < 1 else (0.5 * min(mh, mp), 1.5 * max(mh, mp))


def simulate(theta, seeds, key_seed, tag):
    """Run one job in a fresh process (GPU; CPU fallback). Returns dict of arrays + backend."""
    job, out = JOBS / f"{tag}_job.npz", JOBS / f"{tag}_out.npz"
    np.savez(job, theta=theta.astype(np.float32), network_seeds=seeds, T_ms=T, burn_ms=BURN, key_seed=key_seed)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(pv.ROOT / "scripts/sim_worker.py"),
           str(job), str(out)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        print(f"  GPU worker exited with code {r.returncode}; re-running this job on CPU", flush=True)
        r = subprocess.run(cmd, env={**env, "JAX_PLATFORMS": "cpu"})
        if r.returncode != 0:
            sys.exit(f"simulation job {tag} failed on GPU and CPU")
    d = np.load(out)
    return {k: d[k] for k in d.files}


# ---------------- rejection-sampled cohort (all simulation happens here, one process per round)
prior = Prior()
rng = np.random.default_rng(DRAW_SEED)
slot_off = np.zeros((N_PAT, 10)); slot_on = np.zeros((N_PAT, 10)); slot_seed = np.zeros(N_PAT, int)
lfp_off = np.zeros((N_PAT, T - BURN), np.float32); lfp_on = np.zeros_like(lfp_off)
rates_off = np.zeros((N_PAT, 8)); rates_on = np.zeros((N_PAT, 8)); backend = {}
pending, next_redraw_seed, rejections, rounds = np.arange(N_PAT), REDRAW_SEED0, [], []
t0 = time.time()
for rnd in range(MAX_ROUNDS):
    if not len(pending):
        break
    off, on = prior.sample_population(len(pending), rng)
    if rnd == 0:
        seeds = NET_SEED0 + pending
    else:
        seeds = np.arange(next_redraw_seed, next_redraw_seed + len(pending)); next_redraw_seed += len(pending)
    n = len(pending)
    print(f"round {rnd}: simulating {n} patients (OFF + ON = {2 * n} networks, {T / 1000:g} s)", flush=True)
    ts = time.time()
    res = simulate(np.concatenate([off, on]), np.concatenate([seeds, seeds]), KEY_BASE + rnd, f"round{rnd}")
    backend[f"round{rnd}"] = str(res["backend"])
    ok_c1 = res["V_ok"] & res["lfp_finite"]
    inr = (res["rates"] >= lo) & (res["rates"] <= hi)
    valid = ok_c1[:n] & ok_c1[n:] & inr[:n].all(1) & inr[n:].all(1)
    for j, slot in enumerate(pending):
        if valid[j]:
            slot_off[slot], slot_on[slot], slot_seed[slot] = off[j], on[j], seeds[j]
            lfp_off[slot], lfp_on[slot] = res["lfp"][j], res["lfp"][n + j]
            rates_off[slot], rates_on[slot] = res["rates"][j], res["rates"][n + j]
        else:
            bad = {"OFF": [p for p, b in zip(POPS, inr[j]) if not b], "ON": [p for p, b in zip(POPS, inr[n + j]) if not b]}
            rejections.append({"round": rnd, "slot": int(slot), "network_seed": int(seeds[j]),
                               "C1_ok_off": bool(ok_c1[j]), "C1_ok_on": bool(ok_c1[n + j]),
                               "out_of_range": bad, "theta_off": off[j].round(5).tolist(),
                               "pd_on": float(on[j][0])})
    rounds.append({"round": rnd, "simulated": int(n), "invalid": int((~valid).sum()),
                   "backend": backend[f"round{rnd}"], "wall_s": round(time.time() - ts, 1)})
    print(f"  valid {int(valid.sum())}/{n}, redraws needed {int((~valid).sum())}", flush=True)
    pending = pending[~valid]
sim_wall = time.time() - t0
K1 = not len(pending)
if not K1:
    print(f"K1 FAIL: {len(pending)} patients still invalid after {MAX_ROUNDS} rounds")

# ---------------- device layer and band-power stream
dev_cfg = yaml.safe_load((pv.ROOT / "configs/phase1_sim.yaml").read_text())["device"]
rec_off = np.zeros_like(lfp_off); rec_on = np.zeros_like(lfp_on); bp_off, bp_on = [], []
for i in range(N_PAT):
    rec_off[i] = rec.device_recording(lfp_off[i], dev_cfg, np.random.default_rng(DEVNOISE_OFF0 + i))
    rec_on[i] = rec.device_recording(lfp_on[i], dev_cfg, np.random.default_rng(DEVNOISE_ON0 + i))
    bp_t, b1 = rec.band_power_stream(rec_off[i], dev_cfg); _, b2 = rec.band_power_stream(rec_on[i], dev_cfg)
    bp_off.append(b1); bp_on.append(b2)
bp_off, bp_on = np.asarray(bp_off), np.asarray(bp_on)

# ---------------- cohort-level checks (clean LFP)
def beta_peak(x):
    from fooof import FOOOF
    f, P = q.welch_psd(x)
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    return bool(pk.size and np.any((pk[:, 0] >= 13) & (pk[:, 0] <= 30)))
peak_off = np.array([beta_peak(x) for x in lfp_off]); peak_on = np.array([beta_peak(x) for x in lfp_on])
f, P_off = q.welch_psd(lfp_off); _, P_on = q.welch_psd(lfp_on)
m = (f >= 1) & (f <= 100)
pil = np.load(pv.ROOT / "data/p2_pilot_100/pilot.npz")
fp, Pp = q.welch_psd(pil["lfp"][pil["finite"]])
logPp = np.log10(Pp[:, (fp >= 1) & (fp <= 100)])
env_lo, env_hi = np.percentile(logPp, 5, 0), np.percentile(logPp, 95, 0)
spec_off, spec_on = np.log10(P_off.mean(0)[m]), np.log10(P_on.mean(0)[m])
cov_off = float(np.mean((spec_off >= env_lo) & (spec_off <= env_hi)))
cov_on = float(np.mean((spec_on >= env_lo) & (spec_on <= env_hi)))
beta_pow_off, beta_pow_on = q.band_power(f, P_off), q.band_power(f, P_on)
checks = {
    "K1_all_valid": {"n_valid": int(N_PAT - len(pending)), "redraws": len(rejections), "rounds": rounds, "PASS": bool(K1)},
    "K2_beta_share_off": {"fraction": float(peak_off.mean()), "PASS": bool(peak_off.mean() >= 0.30)},
    "K3_prior_predictive": {"coverage_off": cov_off, "coverage_on": cov_on, "PASS": bool(min(cov_off, cov_on) >= 0.95)},
}
descriptive = {"beta_share_on": float(peak_on.mean()),
               "beta_power_ratio_on_over_off_median": float(np.median(beta_pow_on / beta_pow_off)),
               "fraction_patients_beta_lower_on": float(np.mean(beta_pow_on < beta_pow_off))}

# ---------------- split
perm = np.random.default_rng(SPLIT_SEED).permutation(N_PAT)
dev_idx, test_idx = np.sort(perm[:N_DEV]), np.sort(perm[N_DEV:])
pid = np.array([f"P{i:03d}" for i in range(N_PAT)])
names = list(prior.names)

meta = pv.provenance_record("configs/phase2_prior.yaml", seed=DRAW_SEED, params={},
                            extra={"step": "2.3", "n_patients": N_PAT, "T_ms": T, "burn_ms": BURN, "noise": True,
                                   "param_names": names, "split_seed": SPLIT_SEED, "sim_key_base": KEY_BASE,
                                   "network_seed_base": NET_SEED0, "redraw_seed_base": REDRAW_SEED0,
                                   "device_seed_off_base": DEVNOISE_OFF0, "device_seed_on_base": DEVNOISE_ON0,
                                   "device_config": dev_cfg, "backend": backend,
                                   "phase1_sim_sha256": pv.sha256(pv.ROOT / "configs/phase1_sim.yaml")},
                            require_clean=not DEV)
(DATA / "dev").mkdir(parents=True, exist_ok=True); (DATA / "test_SEALED/recordings").mkdir(parents=True, exist_ok=True)
d = dev_idx
np.savez_compressed(DATA / "dev/cohort_dev.npz", patient_id=pid[d], param_names=np.array(names),
                    theta_off=slot_off[d], theta_on=slot_on[d], network_seed=slot_seed[d],
                    lfp_off=lfp_off[d], lfp_on=lfp_on[d], rec_off=rec_off[d].astype(np.float32),
                    rec_on=rec_on[d].astype(np.float32), bp_t=bp_t, bp_off=bp_off[d], bp_on=bp_on[d],
                    rates_off=rates_off[d], rates_on=rates_on[d], device_seed_off=DEVNOISE_OFF0 + d,
                    device_seed_on=DEVNOISE_ON0 + d, meta=json.dumps(meta))
pv.write_json(DATA / "dev/cohort_dev.json", meta)
t = test_idx
np.savez_compressed(DATA / "test_SEALED/recordings/recordings_test.npz", patient_id=pid[t],
                    rec_off=rec_off[t].astype(np.float32), rec_on=rec_on[t].astype(np.float32), bp_t=bp_t,
                    bp_off=bp_off[t], bp_on=bp_on[t], device_seed_off=DEVNOISE_OFF0 + t,
                    device_seed_on=DEVNOISE_ON0 + t, meta=json.dumps(meta))
pv.write_json(DATA / "test_SEALED/recordings/recordings_test.json", meta)

# ---------------- cohort_summary.csv (dev per patient; test aggregates only, computed BEFORE sealing)
RES.joinpath("tables").mkdir(parents=True, exist_ok=True)
cols = ["section", "patient_id", "statistic", "network_seed"] + names + ["pd_on", "beta_power_off", "beta_power_on",
        "beta_peak_off"] + [f"rate_off_{p}" for p in POPS]
with open(RES / "tables/cohort_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for i in dev_idx:
        w.writerow(["dev", pid[i], "value", int(slot_seed[i])] + [f"{v:.6g}" for v in slot_off[i]] +
                   [f"{slot_on[i][0]:.6g}", f"{beta_pow_off[i]:.6g}", f"{beta_pow_on[i]:.6g}", int(peak_off[i])] +
                   [f"{v:.4g}" for v in rates_off[i]])
    for stat, fn in (("mean", np.mean), ("sd", np.std), ("q25", lambda a, axis: np.percentile(a, 25, axis=axis)),
                     ("median", np.median), ("q75", lambda a, axis: np.percentile(a, 75, axis=axis))):
        cols_v = np.column_stack([slot_off[t], slot_on[t][:, 0], beta_pow_off[t], beta_pow_on[t], peak_off[t], rates_off[t]])
        w.writerow(["test", "", stat, ""] + [f"{v:.6g}" for v in fn(cols_v, axis=0)])

# ---------------- seal the test truths
truth = {"meta": meta, "param_names": names,
         "patients": [{"patient_id": str(pid[i]), "network_seed": int(slot_seed[i]),
                       "theta_off": dict(zip(names, map(float, slot_off[i]))),
                       "theta_on": dict(zip(names, map(float, slot_on[i]))),
                       "rates_off": dict(zip(POPS, map(float, rates_off[i]))),
                       "rates_on": dict(zip(POPS, map(float, rates_on[i])))} for i in test_idx]}
pv.write_json(TRUTH, truth)
CLEAN = DATA / "test_SEALED/clean_SEALED.npz"
np.savez_compressed(CLEAN, patient_id=pid[t], lfp_off=lfp_off[t], lfp_on=lfp_on[t], meta=json.dumps(meta))
for p_ in (TRUTH, CLEAN):
    os.chmod(p_, 0o400)
(RES / "logs").mkdir(parents=True, exist_ok=True)
(RES / "logs/sealing.txt").write_text(
    "Step 2.3 sealed test set. Do not open before step 7.1.\n"
    f"sealed_utc {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
    f"n_test {len(test_idx)}\n"
    f"{pv.sha256(TRUTH)}  data/p2_cohort/test_SEALED/truth_SEALED.json\n"
    f"{pv.sha256(CLEAN)}  data/p2_cohort/test_SEALED/clean_SEALED.npz\n")
pv.write_json(RES / "logs/p2_3_rejections.json", {"rejections": rejections, "rounds": rounds})

summary = {"checks": checks, "descriptive": descriptive, "PASS": all(c["PASS"] for c in checks.values()),
           "n_dev": int(len(dev_idx)), "n_test": int(len(test_idx)), "sim_wall_s": round(sim_wall, 1),
           "dev_ids": pid[dev_idx].tolist(), "provenance": meta}
pv.write_json(RES / "metrics/cohort_validity.json", summary)
print(f"simulation {sim_wall / 60:.1f} min; redraws {len(rejections)} over {len(rounds)} round(s)")
for k, c in checks.items():
    print(f"{k:22s} {'PASS' if c['PASS'] else 'FAIL'}  " +
          ", ".join(f"{kk}={round(vv, 3)}" for kk, vv in c.items() if kk in ("n_valid", "redraws", "fraction", "coverage_off", "coverage_on")))
print("descriptive:", {k: round(v, 3) for k, v in descriptive.items()})
print(f"split: {len(dev_idx)} development, {len(test_idx)} test (sealed; truths not shown)")
print((RES / "logs/sealing.txt").read_text().strip())
print("STEP 2.3 PASS" if summary["PASS"] else "STEP 2.3 FAIL")
