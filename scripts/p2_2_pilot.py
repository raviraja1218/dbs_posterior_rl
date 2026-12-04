"""Step 2.2: pilot of 100 prior samples through the locked simulator (5 s, 1 s burn, noise on).

Targets (PREREGISTRATION §4 step 2.2; operational definitions in CHANGE_LOG step 2.2, written before this run):
  C1 0 NaN/inf: LFP finite and |V| < 200 mV in every population at the end of every run
  C2 >= 90% of runs physiological: every population's rate inside the union of the healthy and PD
     step 1.2 ranges (reference mean +/- 50%); populations whose larger reference mean is < 1 spike/s: <= 5
  C3 >= 30% of runs show a beta peak: FOOOF (2-100 Hz, width 1-8 Hz, min height 0.2, <= 4 peaks, fixed
     aperiodic) on the clean LFP proxy finds a peak centred in 13-30 Hz
  C4 (amended, CHANGE_LOG deviation 2026-12-04) prior predictive coverage: the 5-95% envelope of the pilot
     log-spectra (1-100 Hz) contains, in >= 95% of frequency bins, the mean PD spectrum of step 1.2 and the mean
     OFF and ON spectra of 50 draws from the patient population (seeds 20300-20349). Coverage of the
     noise-free healthy spectrum of step 1.2 is reported descriptively.
Outputs: data/p2_pilot_100/pilot.npz (+ .json), results/phase2/figures/prior_predictive.{pdf,png},
         results/phase2/metrics/pilot_validity.json
"""
import json
import pathlib
import sys
import time

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
N, T, BURN = 100, 5000, 1000
DRAW_SEED = 24
SEEDS = np.arange(20200, 20200 + N)
POP_DRAW_SEED, POP_SEEDS = 25, np.arange(20300, 20350)
POPS = nw.POPS
C1c, C2c, INK, GRID = "#257de0", "#f47230", "#222222", "#dddddd"

# ---------------- amended-C4 population simulation, in its OWN process, before this process touches the GPU
# (a second simulation inside one process segfaulted in jaxlib on the GPU; CHANGE_LOG step 2.2).
# If the GPU child crashes, it is re-run on CPU (same draws, seeds and key) and the backend is recorded.
import os, subprocess  # noqa: E402
POP_FILE = pv.ROOT / "data/p2_pilot_100/population_lfp.npz"
POP_FILE.parent.mkdir(parents=True, exist_ok=True)
_cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore",
        str(pv.ROOT / "scripts/p2_2_population_sim.py"), str(POP_FILE)]
_env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
_r = subprocess.run(_cmd, env=_env)
if _r.returncode != 0:
    print(f"population run on GPU exited with code {_r.returncode}; re-running it on CPU", flush=True)
    _r = subprocess.run(_cmd, env={**_env, "JAX_PLATFORMS": "cpu"})
    if _r.returncode != 0:
        sys.exit("population simulation failed on GPU and CPU")
_pz = np.load(POP_FILE)
l2, n_pop, POP_BACKEND = _pz["lfp"], int(_pz["n_off"]), str(_pz["backend"])

# ---------------- simulate
prior = Prior()
theta = prior.sample(N, np.random.default_rng(DRAW_SEED))
net = nw.Network()
st, ij = net.init(ss.stack_instances(SEEDS), theta.astype(np.float32))
t0 = time.time()
st, counts, lfp, _ = net.run(st, ij, theta.astype(np.float32), T, jax.random.PRNGKey(DRAW_SEED), noise=True)
counts, lfp = np.asarray(counts)[:, BURN:], np.asarray(lfp)[:, BURN:]
wall = time.time() - t0
V_ok = np.all([np.isfinite(np.asarray(st[p]["V"])).all(1) & (np.abs(np.asarray(st[p]["V"])) < 200).all(1)
               for p in POPS], axis=0)
finite = V_ok & np.isfinite(lfp).all(1)
rates = counts.sum(1) / 10 / ((T - BURN) / 1000)                              # (N, 8)
print(f"simulated {N} x {T / 1000:.0f} s in {wall:.1f} s; finite {finite.sum()}/{N}")

# ---------------- C2 physiological rates
REF = json.loads((pv.ROOT / "configs/phase1_reference_rates.json").read_text())["states"]
lo, hi = np.zeros(len(POPS)), np.zeros(len(POPS))
for i, p in enumerate(POPS):
    mh, mp = REF["healthy"][p]["mean"], REF["pd"][p]["mean"]
    if max(mh, mp) < 1:
        lo[i], hi[i] = 0.0, 5.0
    else:
        lo[i], hi[i] = 0.5 * min(mh, mp), 1.5 * max(mh, mp)
in_range = (rates >= lo) & (rates <= hi)
physio = finite & in_range.all(1)

# ---------------- C3 beta peak
def beta_peak(x):
    from fooof import FOOOF
    f, P = q.welch_psd(x)
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    return bool(pk.size and np.any((pk[:, 0] >= 13) & (pk[:, 0] <= 30)))
beta = np.array([beta_peak(x) if ok else False for x, ok in zip(lfp, finite)])

# ---------------- C4 prior predictive envelope vs step 1.2 spectra
f, P = q.welch_psd(lfp[finite])
m = (f >= 1) & (f <= 100)
logP = np.log10(P[:, m])
env_lo, env_hi = np.percentile(logP, 5, axis=0), np.percentile(logP, 95, axis=0)
ref_spec, cover = {}, {}
for state in ("healthy", "pd"):
    d = np.load(pv.ROOT / f"data/p1_validation_runs/p1_2_jax_{state}.npz")
    fr, Pr = q.welch_psd(d["lfp"][:, 1000:])
    ref_spec[state] = np.log10(Pr.mean(0)[(fr >= 1) & (fr <= 100)])
    cover[state] = float(np.mean((ref_spec[state] >= env_lo) & (ref_spec[state] <= env_hi)))

# amended C4 (CHANGE_LOG deviation, 2026-12-04): population draws, OFF and ON, separate seeds
# OFF and ON run as ONE batch of 2 x 50 = 100 networks: same batch shape as the main pilot run,
# so the already-compiled XLA executable is reused (a second compile for batch 50 segfaulted on GPU).
pop_spec = {}
for name, sl in (("population_off", slice(0, n_pop)), ("population_on", slice(n_pop, 2 * n_pop))):
    f2, P2 = q.welch_psd(l2[sl, BURN:])
    pop_spec[name] = np.log10(P2.mean(0)[(f2 >= 1) & (f2 <= 100)])
    cover[name] = float(np.mean((pop_spec[name] >= env_lo) & (pop_spec[name] <= env_hi)))

checks = {
    "C1_no_nan": {"n_finite": int(finite.sum()), "PASS": bool(finite.all())},
    "C2_physiological": {"fraction": float(physio.mean()), "per_population_in_range": dict(zip(POPS, in_range.mean(0).round(3).tolist())),
                         "ranges": {p: [float(lo[i]), float(hi[i])] for i, p in enumerate(POPS)}, "PASS": bool(physio.mean() >= 0.90)},
    "C3_beta_share": {"fraction": float(beta.mean()), "PASS": bool(beta.mean() >= 0.30)},
    "C4_prior_predictive": {"coverage_pd": cover["pd"], "coverage_population_off": cover["population_off"],
                            "coverage_population_on": cover["population_on"],
                            "coverage_healthy (descriptive, deviation)": cover["healthy"],
                            "PASS": bool(min(cover["pd"], cover["population_off"], cover["population_on"]) >= 0.95)},
}
summary = {"checks": checks, "PASS": all(c["PASS"] for c in checks.values()), "wall_s": wall,
           "validity_rate": float((finite & physio).mean()), "population_backend": POP_BACKEND}

# ---------------- save data
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=DRAW_SEED, params={},
                            extra={"network_seeds": [int(SEEDS[0]), int(SEEDS[-1])], "T_ms": T, "burn_ms": BURN,
                                   "noise": True, "param_names": list(nw.PARAM_NAMES),
                                   "phase1_sim_sha256": pv.sha256(pv.ROOT / "configs/phase1_sim.yaml")},
                            require_clean=not DEV)
D = pv.ROOT / "data/p2_pilot_100"; D.mkdir(parents=True, exist_ok=True)
np.savez_compressed(D / "pilot.npz", theta=theta, network_seeds=SEEDS, lfp=lfp.astype(np.float32), rates=rates,
                    finite=finite, physiological=physio, beta_peak=beta, meta=json.dumps(meta))
pv.write_json(D / "pilot.json", meta)
summary["provenance"] = meta

# ---------------- figure (S4 Fig, pilot part)
FIG = pv.ROOT / "results/phase2/figures"; FIG.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
ax.fill_between(f[m], 10 ** env_lo, 10 ** env_hi, color="#999999", alpha=0.3, lw=0, label="Pilot 5–95% envelope")
ax.semilogy(f[m], 10 ** np.median(logP, 0), color="#555555", lw=1.2, label="Pilot median")
ax.semilogy(f[m], 10 ** ref_spec["healthy"], color=C1c, lw=2, label="Step 1.2 healthy (mean)")
ax.semilogy(f[m], 10 ** ref_spec["pd"], color=C2c, lw=2, label="Step 1.2 PD (mean)")
ax.semilogy(f[m], 10 ** pop_spec["population_off"], color=C2c, lw=1.2, ls="--", label="Patient population OFF (mean)")
ax.semilogy(f[m], 10 ** pop_spec["population_on"], color=C1c, lw=1.2, ls="--", label="Patient population ON (mean)")
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("LFP proxy power"); ax.set_title("Prior predictive spectra", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
ax.boxplot([rates[finite, i] for i in range(len(POPS))], showfliers=True,
           medianprops={"color": INK}, flierprops={"markersize": 3})
ax.set_xticks(range(1, len(POPS) + 1), [p.upper() for p in POPS])
for i in range(len(POPS)):
    ax.plot([i + 0.6, i + 1.4], [lo[i]] * 2, color=C2c, lw=1.2); ax.plot([i + 0.6, i + 1.4], [hi[i]] * 2, color=C2c, lw=1.2)
ax.set_ylabel("Firing rate (spikes/s)"); ax.set_title("Pilot rates vs physiological ranges (orange)", fontsize=10, color=INK)
for a in axes:
    a.grid(color=GRID, lw=0.6); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"prior_predictive.{ext}", dpi=300)
plt.close(fig)

pv.write_json(pv.ROOT / "results/phase2/metrics/pilot_validity.json", summary)
for k, c in checks.items():
    print(f"{k:22s} {'PASS' if c['PASS'] else 'FAIL'}  " + ", ".join(f"{kk}={round(vv, 3)}" for kk, vv in c.items() if kk.startswith(("fraction", "n_finite", "coverage"))))
print("per-population fraction in range:", checks["C2_physiological"]["per_population_in_range"])
print("STEP 2.2", "PASS" if summary["PASS"] else "FAIL")
