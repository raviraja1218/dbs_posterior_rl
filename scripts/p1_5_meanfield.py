"""Step 1.5 (part a): mean-field STN-GPe model, healthy vs PD, comparison with the spiking model.

Gates (PREREGISTRATION §4 step 1.5 "mean-field model shows beta under dopamine loss", definitions in
CHANGE_LOG step 1.5): 10 noise seeds x 10 s (1 s burn), default parameters.
  M1 PD (pd = 1): FOOOF finds a peak centred in 13-30 Hz in >= 8/10 runs
  M2 7-35 Hz power of the mean-field LFP proxy, PD/healthy (means) >= 2
Descriptive: DBS frequency effect in the mean-field model (20-180 Hz), Fig 2E overlay with the spiking
model's step 1.2 spectra.
Outputs: results/phase1/figures/meanfield_beta.{pdf,png}, results/phase1/metrics/meanfield_check.json
"""
import json
import pathlib
import sys

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator.meanfield import MeanField  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
C1, C2, INK, GRID = "#257de0", "#f47230", "#222222", "#dddddd"
FIG = pv.ROOT / "results/phase1/figures"; FIG.mkdir(parents=True, exist_ok=True)
N, T, BURN = 10, 10000, 1000
mf = MeanField()


def fooof_beta_peak(f, P):
    from fooof import FOOOF
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    return bool(pk.size and np.any((pk[:, 0] >= 13) & (pk[:, 0] <= 30)))


res = {}
for state, pd in (("healthy", 0.0), ("pd", 1.0)):
    _, lfp, S, G = mf.run(mf.params(N, pd=pd), T, jax.random.PRNGKey(15))
    f, P = q.welch_psd(lfp[:, BURN:])
    res[state] = dict(f=f, P=P, bp=q.band_power(f, P, (7, 35)), peaks=[fooof_beta_peak(f, P[i]) for i in range(N)],
                      S=float(S[:, BURN:].mean()), G=float(G[:, BURN:].mean()),
                      peak_hz=float(q.peak_freq(f, P.mean(0), (7, 35))))
    print(f"{state:8s} STN {res[state]['S']:.1f}  GPe {res[state]['G']:.1f} spikes/s  peak {res[state]['peak_hz']} Hz")

n_pk = sum(res["pd"]["peaks"])
ratio = float(res["pd"]["bp"].mean() / res["healthy"]["bp"].mean())
gates = {"M1_pd_beta_peak": {"runs_with_13_30_peak": int(n_pk), "PASS": bool(n_pk >= 8)},
         "M2_power_ratio": {"ratio": ratio, "PASS": bool(ratio >= 2)}}

# DBS effect (descriptive)
base = res["pd"]["bp"]
dbs = {}
for fr in (20, 60, 130, 180):
    _, l, _, _ = mf.run(mf.params(N, pd=1.0), T, jax.random.PRNGKey(15), dbs_amp=300.0, dbs_freq=fr)
    f, P = q.welch_psd(l[:, BURN:])
    dbs[fr] = float(100 * (q.band_power(f, P, (7, 35)) / base - 1).mean())
print("mean-field DBS change in 7-35 Hz power (%):", {k: round(v, 1) for k, v in dbs.items()})

# Fig 2E: spectral shape, spiking vs mean-field (each normalised to its 1-100 Hz power)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, state in zip(axes, ("healthy", "pd")):
    sp = np.load(pv.ROOT / f"data/p1_validation_runs/p1_2_jax_{state}.npz")
    fs, Ps = q.welch_psd(sp["lfp"][:, BURN:])
    for f, P, col, lab in ((fs, Ps.mean(0), C1, "Spiking network (STN LFP proxy)"),
                           (res[state]["f"], res[state]["P"].mean(0), C2, "Mean-field STN–GPe")):
        m = (f >= 1) & (f <= 100)
        ax.semilogy(f[m], P[m] / np.trapezoid(P[m], f[m]), color=col, lw=1.8, label=lab)
    ax.axvspan(13, 30, color="#999999", alpha=0.08, lw=0)
    ax.set_title("Healthy" if state == "healthy" else "PD (dopamine loss)", fontsize=10, color=INK)
    ax.set_xlabel("Frequency (Hz)"); ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Normalised power"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"meanfield_beta.{ext}", dpi=300)
plt.close(fig)

summary = {"gates": gates, "PASS": all(g["PASS"] for g in gates.values()),
           "descriptive": {"pd_peak_hz": res["pd"]["peak_hz"], "healthy_peak_hz": res["healthy"]["peak_hz"],
                           "rates": {s: {"STN": res[s]["S"], "GPe": res[s]["G"]} for s in res},
                           "dbs_change_pct": dbs},
           "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=15, params={},
                                              extra={"model": "meanfield"}, require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase1/metrics/meanfield_check.json", summary)
for k, g in gates.items():
    print(f"{k:22s} {'PASS' if g['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")
