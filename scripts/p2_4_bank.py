"""Step 2.4: simulation bank for NPE training, built in stages 1,000 -> 10,000 -> 200,000 items.

usage: python scripts/p2_4_bank.py --stage {1,2,3}      (re-running a stage resumes unfinished batches)

Pre-declared design (CHANGE_LOG step 2.4, written before the run):
  items        200,000 prior draws (configs/phase2_prior.yaml, NOT the population distribution), all drawn at
               bank creation from rng seed 28; item i: network seed 1,000,000 + i, device-noise seed
               2,000,000 + i (Phase 3 applies the device layer at feature time), simulator noise key derived
               from batch key seed 3,000,000 + first item index (per-item key stored)
  stages       1: items 0-999; 2: items 1,000-9,999; 3: items 10,000-199,999. Stage k runs only if stage k-1
               passed
  simulation   5 s, first 1 s discarded, noise on; batches of up to 2048, each in its own worker process
               (sim_worker.py; one GPU simulation per process); GPU tried twice, then CPU
  stored       zarr v2 group data/p2_sim_bank/bank_v1.zarr, chunks of 2048 rows: theta (10), network_seed,
               device_seed, noise_key (2 x uint32), lfp (4000 x float32, clean proxy), rates (8), flags
               finite / physiological / spectral_ok / valid, beta_peak (-1 = not checked), stage, backend
               (0 GPU, 1 CPU), done. No spikes or voltages
  validity     finite = C1 of step 2.2; physiological = C2 of step 2.2 (same ranges); spectral_ok = Welch PSD
               (1 s Hann) finite and > 0 at every 1-100 Hz bin and LFP SD > 0. valid = all three
  beta share   FOOOF beta peak (step 2.2 settings) on a random subsample of min(5000, stage size) items per
               stage, rng seed 29 + stage; descriptive
  target       per stage: |valid rate - pilot validity rate (pilot_validity.json)| <= 0.02, and bank size on
               disk <= 40 GB. Invalid items stay in the bank, flagged
outputs        results/phase2/metrics/bank_validity_by_stage.csv (one row per stage)
"""
import argparse
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
ap.add_argument("--dev", action="store_true"); args = ap.parse_args()
DEV, STAGE = args.dev, args.stage
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start

POPS = ("th", "stn", "gpe", "gpi", "d2", "d1", "rs", "fsi")
T, BURN = 5000, 1000
if DEV:
    N_TOTAL, BATCH, STAGES, BETA_SUB = 160, 32, {1: (0, 40), 2: (40, 100), 3: (100, 160)}, 30
    BANK = pathlib.Path("/tmp/p2_4_dev/bank_v1.zarr"); RES = pathlib.Path("/tmp/p2_4_dev/results")
else:
    N_TOTAL, BATCH, STAGES, BETA_SUB = 200_000, 2048, {1: (0, 1000), 2: (1000, 10_000), 3: (10_000, 200_000)}, 5000
    BANK = pv.ROOT / "data/p2_sim_bank/bank_v1.zarr"; RES = pv.ROOT / "results/phase2"
DRAW_SEED, NET0, DEVSEED0, KEY0, SUB_SEED0 = 28, 1_000_000, 2_000_000, 3_000_000, 29
CSV = RES / "metrics/bank_validity_by_stage.csv"
JOBS = pathlib.Path("/tmp/p2_4_jobs"); JOBS.mkdir(exist_ok=True)
PILOT_VALID = json.loads((pv.ROOT / "results/phase2/metrics/pilot_validity.json").read_text())["validity_rate"]

# ---------------- stage order
rows = list(csv.DictReader(open(CSV))) if CSV.exists() else []
if STAGE > 1 and not any(r["stage"] == str(STAGE - 1) and r["PASS"] == "True" for r in rows):
    sys.exit(f"stage {STAGE - 1} has not passed; stage {STAGE} does not run")

REF = json.loads((pv.ROOT / "configs/phase1_reference_rates.json").read_text())["states"]
lo, hi = np.zeros(8), np.zeros(8)
for i, p in enumerate(POPS):
    mh, mp = REF["healthy"][p]["mean"], REF["pd"][p]["mean"]
    lo[i], hi[i] = (0.0, 5.0) if max(mh, mp) < 1 else (0.5 * min(mh, mp), 1.5 * max(mh, mp))

# ---------------- open or create the bank
prior = Prior()
theta_all = prior.sample(N_TOTAL, np.random.default_rng(DRAW_SEED)).astype(np.float32)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=DRAW_SEED, params={},
                            extra={"step": "2.4", "stage": STAGE, "T_ms": T, "burn_ms": BURN, "noise": True,
                                   "param_names": list(prior.names), "network_seed_base": NET0,
                                   "device_seed_base": DEVSEED0, "key_seed_base": KEY0, "batch": BATCH,
                                   "stages": {str(k): list(v) for k, v in STAGES.items()},
                                   "phase1_sim_sha256": pv.sha256(pv.ROOT / "configs/phase1_sim.yaml")},
                            require_clean=not DEV)
if not BANK.exists():
    if STAGE != 1:
        sys.exit("bank does not exist; run stage 1 first")
    BANK.parent.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(str(BANK), mode="w")
    ch = (BATCH,)
    g.create_dataset("theta", data=theta_all, chunks=(BATCH, 10))
    g.create_dataset("network_seed", data=NET0 + np.arange(N_TOTAL, dtype=np.int64), chunks=ch)
    g.create_dataset("device_seed", data=DEVSEED0 + np.arange(N_TOTAL, dtype=np.int64), chunks=ch)
    g.zeros("noise_key", shape=(N_TOTAL, 2), chunks=(BATCH, 2), dtype="u4")
    g.zeros("lfp", shape=(N_TOTAL, T - BURN), chunks=(BATCH, T - BURN), dtype="f4")
    g.zeros("rates", shape=(N_TOTAL, 8), chunks=(BATCH, 8), dtype="f4")
    for name in ("finite", "physiological", "spectral_ok", "valid", "done"):
        g.zeros(name, shape=(N_TOTAL,), chunks=ch, dtype=bool)
    g.full("beta_peak", -1, shape=(N_TOTAL,), chunks=ch, dtype="i1")
    g.full("stage", 0, shape=(N_TOTAL,), chunks=ch, dtype="i1")
    g.full("backend", -1, shape=(N_TOTAL,), chunks=ch, dtype="i1")
    g.attrs["provenance"] = meta
    g.attrs["param_names"] = list(prior.names)
    g.attrs["pop_names"] = list(POPS)
    g.attrs["stage_provenance"] = {}
    print(f"created {BANK} ({N_TOTAL} items)", flush=True)
g = zarr.open_group(str(BANK), mode="r+")
if not np.array_equal(g["theta"][:], theta_all):
    sys.exit("stored theta differs from the seed-28 draw: bank is not this design")
sp = dict(g.attrs["stage_provenance"]); sp[str(STAGE)] = meta; g.attrs["stage_provenance"] = sp


def simulate(theta, seeds, key_seed, tag):
    job, out = JOBS / f"{tag}_job.npz", JOBS / f"{tag}_out.npz"
    np.savez(job, theta=theta, network_seeds=seeds, T_ms=T, burn_ms=BURN, key_seed=key_seed)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(pv.ROOT / "scripts/sim_worker.py"),
           str(job), str(out)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for attempt, extra in ((1, {}), (2, {}), (3, {"JAX_PLATFORMS": "cpu"})):
        r = subprocess.run(cmd, env={**env, **extra})
        if r.returncode == 0:
            break
        print(f"  worker attempt {attempt} exited with code {r.returncode}", flush=True)
    else:
        sys.exit(f"batch {tag} failed on GPU (twice) and CPU")
    d = np.load(out); res = {k: d[k] for k in d.files}
    job.unlink(); out.unlink()
    return res


# ---------------- simulate the stage, batch by batch (resumable)
a, b = STAGES[STAGE]
starts = list(range(a, b, BATCH)); t0 = time.time(); n_run = 0
for k, s in enumerate(starts):
    e = min(s + BATCH, b)
    if g["done"][s:e].all():
        continue
    tb = time.time()
    res = simulate(theta_all[s:e], NET0 + np.arange(s, e), KEY0 + s, f"b{s}")
    lfp, rates = res["lfp"], res["rates"].astype(np.float32)
    finite = res["V_ok"] & res["lfp_finite"]
    physio = finite & ((rates >= lo) & (rates <= hi)).all(1)
    f, P = q.welch_psd(np.nan_to_num(lfp))
    m = (f >= 1) & (f <= 100)
    spec = finite & np.isfinite(P[:, m]).all(1) & (P[:, m] > 0).all(1) & (np.nanstd(lfp, 1) > 0)
    g["lfp"][s:e] = lfp; g["rates"][s:e] = rates; g["noise_key"][s:e] = res["keys"]
    g["finite"][s:e] = finite; g["physiological"][s:e] = physio; g["spectral_ok"][s:e] = spec
    g["valid"][s:e] = finite & physio & spec; g["stage"][s:e] = STAGE
    g["backend"][s:e] = 0 if str(res["backend"]) == "gpu" else 1
    g["done"][s:e] = True
    n_run += 1
    el = time.time() - t0; left = sum(1 for s2 in starts[k + 1:] if not g["done"][s2:min(s2 + BATCH, b)].all())
    print(f"  batch {k + 1}/{len(starts)} items {s}-{e - 1}: valid {int((finite & physio & spec).sum())}/{e - s}, "
          f"{time.time() - tb:.0f} s; ~{el / n_run * left / 60:.0f} min left", flush=True)

# ---------------- stage validity
done = g["done"][a:b]
if not done.all():
    sys.exit(f"stage {STAGE}: {int((~done).sum())} items not simulated")
fin, phy, spc, val = (g[n][a:b] for n in ("finite", "physiological", "spectral_ok", "valid"))
sub = np.sort(np.random.default_rng(SUB_SEED0 + STAGE).choice(np.arange(a, b), size=min(BETA_SUB, b - a), replace=False))


def beta_peak(x):
    from fooof import FOOOF
    f, P = q.welch_psd(x)
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    return bool(pk.size and np.any((pk[:, 0] >= 13) & (pk[:, 0] <= 30)))


lfp_sub, fin_sub = g["lfp"].get_orthogonal_selection((sub, slice(None))), g["finite"].get_orthogonal_selection(sub)
bp = np.array([beta_peak(x) if ok else False for x, ok in zip(lfp_sub, fin_sub)])
g["beta_peak"].set_orthogonal_selection(sub, bp.astype(np.int8))
size_gb = sum(p.stat().st_size for p in BANK.rglob("*") if p.is_file()) / 1e9
free_gb = shutil.disk_usage(str(BANK)).free / 1e9
vrate = float(val.mean())
row = {"stage": STAGE, "first_item": a, "last_item": b - 1, "n_items": b - a, "valid_rate": round(vrate, 4),
       "finite_rate": round(float(fin.mean()), 4), "physiological_rate": round(float(phy.mean()), 4),
       "spectral_ok_rate": round(float(spc.mean()), 4), "pilot_valid_rate": PILOT_VALID,
       "abs_diff_vs_pilot": round(abs(vrate - PILOT_VALID), 4), "beta_share_subsample": round(float(bp.mean()), 4),
       "beta_subsample_n": int(len(sub)), "cpu_items": int((g["backend"][a:b] == 1).sum()),
       "bank_size_GB": round(size_gb, 3), "free_disk_GB": round(free_gb, 1),
       "sim_wall_min": round((time.time() - t0) / 60, 1), "git_hash": meta["git_hash"],
       "PASS": bool(abs(vrate - PILOT_VALID) <= 0.02 and size_gb <= 40)}
rows = [r for r in rows if r["stage"] != str(STAGE)] + [{k: str(v) for k, v in row.items()}]
CSV.parent.mkdir(parents=True, exist_ok=True)
with open(CSV, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["stage"]))
for k_, v_ in row.items():
    print(f"  {k_:22s} {v_}")
print(f"STEP 2.4 STAGE {STAGE}", "PASS" if row["PASS"] else "FAIL")
sys.exit(0 if row["PASS"] else 1)
