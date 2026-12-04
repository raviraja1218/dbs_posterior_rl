"""Step 4.3: posterior predictive checks with the locked simulator (development patients, OFF state).

Definitions (CHANGE_LOG step 4.3, written before the run):
  draws      per dev patient, 50 of its 1,000 step-4.1 posterior samples (physical units), chosen at random
             (numpy seed 101; the samples are stored member by member, so the first 50 would come from one
             ensemble member only). Reference (descriptive): 50 prior-v2 draws (numpy seed 102), shared by all patients
  simulation locked simulator, 61 s, first 1 s dropped, noise on; network seed 7,000,000 + k (a NEW instance: the
             patient's own network seed is part of the truth); simulator key 7,200,000 + job; one worker process per
             job of <= 500 networks (one-GPU-simulation-per-process rule); resumable
  recording  device layer with seed 7,100,000 + k, then the patient pipeline: 100-bin log10 spectrum, median over
             15 windows of 4 s (dbsrl.features.log_spectrum) - exactly how the patient's own spectrum was made
  distance   log-spectral distance (LSD) over the 100 bins (1-100 Hz) between a simulated spectrum and the patient's
             dev_L_off: RMS of the difference, in the units the PREREGISTRATION 4.3 row states (dB = 10 x log10 units;
             otherwise log10 units). Per patient: median LSD over its 50 posterior-predictive draws
  target     median over patients of the per-patient median LSD below the PREREGISTRATION 4.3 limit; every patient
             above the limit is listed. Non-finite simulations are counted and excluded
outputs    data/p4_ppc/job*.npz (spectra, rates, provenance), results/phase4/metrics/ppc.json,
           results/phase4/tables/ppc_per_patient.csv, results/phase4/figures/ppc_spectra.{pdf,png} (Fig S6)
"""
import csv
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.features import log_spectrum  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT

# ---------------- pre-registered limit (read before any simulation)
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*4\.3\s*\|", l.strip())]
print("PREREGISTRATION row 4.3:", row[0] if row else "(none found)")
# The 4.3 row may state an absolute limit ("< 2 dB") or a RELATIVE one ("< 50% of the median distance between
# different dev patients"). A relative limit is computed from the dev patients' own OFF spectra (all pairs of
# different patients, same LSD definition), before any simulated spectrum is compared.
REL = re.search(r"(?:<=|≤|<)\s*([0-9]*\.?[0-9]+)\s*%\s*of the median distance between different dev patients", row[0]) if row else None
lims = [] if REL else (re.findall(r"(?:<=|≤|<|below)\s*([0-9]*\.?[0-9]+)\s*(dB)?", row[0]) if row else [])
if not REL and len(lims) != 1:
    sys.exit("STEP 4.3 STOPPED before any simulation: could not read ONE distance limit from the 4.3 row")
DB = ("dB" in row[0])
UNIT = "dB" if DB else "log10 units"
_scale = 10.0 if DB else 1.0
if REL:
    _L = np.load(R / "data/p3_features/cohort_features.npz")["dev_L_off"]
    _iu = np.triu_indices(len(_L), 1)
    _pair = _scale * np.sqrt(((_L[:, None, :] - _L[None, :, :]) ** 2).mean(-1))[_iu]
    BETWEEN = float(np.median(_pair)); LIMIT = float(REL.group(1)) / 100 * BETWEEN
    print(f"pre-registered limit (relative): {REL.group(1)}% of the median between-patient LSD {BETWEEN:.4f} "
          f"({len(_pair)} pairs of dev patients, OFF) = {LIMIT:.4f} {UNIT}")
else:
    BETWEEN = None; LIMIT = float(lims[0][0])
    print(f"pre-registered limit: median LSD < {LIMIT} {UNIT}")

N_PAT_USE, N_DRAW, N_PRIOR, T, BURN, JOB = (2, 3, 3, 9000, 1000, 4) if DEV else (50, 50, 50, 61000, 1000, 500)
prior = Prior(); names = list(prior.names)
P = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
C = np.load(R / "data/p3_features/cohort_features.npz")
ids = [str(i) for i in P["patient_id"]][:N_PAT_USE]
assert ids == [str(i) for i in C["dev_ids"]][:N_PAT_USE]
pick = np.random.default_rng(101).choice(P["samples_phys_off"].shape[1], size=N_DRAW, replace=False)
theta_post = P["samples_phys_off"][:N_PAT_USE][:, pick].reshape(-1, 10)                 # (patients*draws, 10)
theta_prior = prior.sample(N_PRIOR, np.random.default_rng(102))
theta = np.concatenate([theta_post, theta_prior]).astype(np.float32)
kind = np.array(["post"] * len(theta_post) + ["prior"] * len(theta_prior))
owner = np.concatenate([np.repeat(np.arange(N_PAT_USE), N_DRAW), np.full(N_PRIOR, -1)])
K = len(theta)
net_seed, dev_seed = 7_000_000 + np.arange(K), 7_100_000 + np.arange(K)
devcfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
OUT = (pathlib.Path("/tmp/p4_ppc_dev") if DEV else R / "data/p4_ppc"); OUT.mkdir(parents=True, exist_ok=True)
JOBS = pathlib.Path("/tmp/p4_ppc_jobs"); JOBS.mkdir(exist_ok=True)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=101, params={},
                            extra={"step": "4.3", "T_ms": T, "burn_ms": BURN, "noise": True, "draws_per_patient": N_DRAW,
                                   "prior_draws": N_PRIOR, "network_seed_base": 7_000_000, "device_seed_base": 7_100_000,
                                   "key_seed_base": 7_200_000, "lsd_unit": UNIT, "limit": LIMIT},
                            require_clean=not DEV)
t0 = time.time()
starts = list(range(0, K, JOB))
for j, s in enumerate(starts):
    f = OUT / f"job{j:03d}.npz"
    if f.exists():
        continue
    e = min(s + JOB, K)
    job, out = JOBS / f"job{j}.npz", JOBS / f"out{j}.npz"
    np.savez(job, theta=theta[s:e], network_seeds=net_seed[s:e], T_ms=T, burn_ms=BURN, key_seed=7_200_000 + j)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(R / "scripts/sim_worker.py"), str(job), str(out)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for attempt, extra in ((1, {}), (2, {}), (3, {"JAX_PLATFORMS": "cpu"})):
        if subprocess.run(cmd, env={**env, **extra}).returncode == 0:
            break
        print(f"  job {j} attempt {attempt} failed", flush=True)
    else:
        sys.exit(f"job {j} failed on GPU (twice) and CPU")
    d = np.load(out)
    ok = d["V_ok"] & d["lfp_finite"]
    Ls = np.full((e - s, 100), np.nan, np.float32)
    for i in range(e - s):
        if ok[i]:
            Ls[i] = log_spectrum(rec.device_recording(d["lfp"][i], devcfg, np.random.default_rng(int(dev_seed[s + i]))))
    np.savez_compressed(f, log_spectrum=Ls, rates=d["rates"], ok=ok, theta=theta[s:e], network_seed=net_seed[s:e],
                        device_seed=dev_seed[s:e], kind=kind[s:e], owner=owner[s:e], meta=json.dumps(meta))
    job.unlink(); out.unlink()
    el = time.time() - t0
    print(f"  job {j + 1}/{len(starts)}: {e - s} networks, {int(ok.sum())} finite; {el / 60:.1f} min", flush=True)

# ---------------- distances
Z = [np.load(OUT / f"job{j:03d}.npz") for j in range(len(starts))]
Lsim = np.concatenate([z["log_spectrum"] for z in Z]); oks = np.concatenate([z["ok"] for z in Z])
scale = 10.0 if DB else 1.0
pat = C["dev_L_off"][:N_PAT_USE]
lsd = lambda a, b: scale * np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
rows, med_post, med_prior = [], [], []
Lprior = Lsim[kind == "prior"][oks[kind == "prior"]]
for i, p in enumerate(ids):
    sel = (owner == i) & oks
    dpost = lsd(Lsim[sel], pat[i]); dprior = lsd(Lprior, pat[i])
    med_post.append(np.median(dpost)); med_prior.append(np.median(dprior))
    rows.append({"patient_id": p, "n_valid_draws": int(sel.sum()), "median_lsd_posterior": float(np.median(dpost)),
                 "median_lsd_prior": float(np.median(dprior)), "above_limit": bool(np.median(dpost) >= LIMIT)})
overall = float(np.median(med_post)); PASS = overall < LIMIT
fails = [r["patient_id"] for r in rows if r["above_limit"]]
T_ = R / "results/phase4/tables"; T_.mkdir(parents=True, exist_ok=True)
with open(T_ / "ppc_per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pv.write_json(R / "results/phase4/metrics/ppc.json", {
    "limit": LIMIT, "unit": UNIT, "prereg_row": row[0], "between_patient_median_lsd": BETWEEN, "median_lsd_posterior": overall,
    "median_lsd_prior_reference": float(np.median(med_prior)), "patients_above_limit": fails,
    "n_simulations": int(K), "n_nonfinite": int((~oks).sum()), "PASS": bool(PASS), "provenance": meta})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
f_hz = np.arange(1, 101)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
order = np.argsort(ids)
for ax, i in zip(axes.ravel()[:7], order[:7]):
    sel = (owner == i) & oks
    ax.fill_between(f_hz, *np.percentile(Lprior, [5, 95], 0), color="#dddddd", lw=0, label="Prior predictive 5-95%")
    ax.fill_between(f_hz, *np.percentile(Lsim[sel], [5, 95], 0), color="#9ecae1", lw=0, label="Posterior predictive 5-95%")
    ax.plot(f_hz, pat[i], color="#d55e00", lw=1, label="Patient recording")
    ax.set_xscale("log"); ax.set_title(f"{ids[i]}  LSD {rows[i]['median_lsd_posterior']:.2f}")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
for ax in axes[1, :3]:
    ax.set_xlabel("Frequency (Hz)")
for ax in axes[:, 0]:
    ax.set_ylabel("log10 power")
axh = axes.ravel()[7]
hb = np.linspace(0, max(max(med_post), max(med_prior), LIMIT) * 1.05, 25)
axh.hist(med_post, bins=hb, color="#0072b2", alpha=0.85, label="posterior")
axh.hist(med_prior, bins=hb, histtype="step", color="#777777", label="prior")
axh.axvline(LIMIT, color="#d55e00", ls="--", lw=1, label="limit")
if BETWEEN is not None:
    axh.axvline(BETWEEN, color="#555555", ls=":", lw=1, label="between patients")
axh.set_xlabel(f"Median LSD per patient ({UNIT})"); axh.set_ylabel("Patients"); axh.legend(loc="upper right")
h, l = axes[0, 0].get_legend_handles_labels()
fig.tight_layout()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99))
fig.suptitle(f"Posterior predictive checks, development patients (OFF): median LSD {overall:.2f} vs limit {LIMIT:.3g} {UNIT}",
             x=0.01, y=1.10, ha="left", fontsize=9)
F = R / "results/phase4/figures"; F.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(F / f"ppc_spectra.{ext}")
plt.close(fig)
print(f"simulations: {K} ({int((~oks).sum())} non-finite), {(time.time() - t0) / 60:.1f} min")
print(f"median LSD (posterior predictive): {overall:.3f} {UNIT}; prior-predictive reference {np.median(med_prior):.3f}")
print(f"patients above the limit: {len(fails)} {fails}")
print("STEP 4.3 PASS" if PASS else "STEP 4.3 FAIL")
