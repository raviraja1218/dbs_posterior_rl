"""Step 1.2: full JAX network, healthy vs PD (10 seeds x 10 s each, first 1 s discarded).

Gates (PREREGISTRATION §4 step 1.2 + CHANGE_LOG D2, D5 and the 1.2 definitions, all set before this run):
  G1 rates: every population's mean within the reference mean +/- 50%
     (populations with reference mean < 1 spike/s: |JAX - ref| <= 0.5 spike/s)
  G2 direction PD vs healthy: STN up, GPi up, striatum D2 up, GPe down
  (G3 basal ganglia < 40 spikes/s: reported descriptively, CHANGE_LOG 1.2-C3)
  G4 7-35 Hz power of the LFP proxy, PD/healthy (means over seeds) >= 2
  G5 oscillation peak only in PD: FOOOF (2-100 Hz, peak width 1-8 Hz, min height 0.2, max 4 peaks)
     finds a peak centred in 7-35 Hz in >= 8/10 PD seeds and <= 2/10 healthy seeds
Outputs: data/p1_validation_runs/p1_2_jax_{healthy,pd}.npz, results/phase1/figures/network_{rasters,
spectra,rates}.{pdf,png}, results/phase1/metrics/network_check.json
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
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
REF = json.loads((pv.ROOT / "configs/phase1_reference_rates.json").read_text())
SEEDS, T_MS, BURN = REF["seeds"], REF["T_ms"], REF["burn_ms"]
POPS = nw.POPS
NAMES = dict(th="Thalamus", stn="STN", gpe="GPe", gpi="GPi", d2="Striatum D2", d1="Striatum D1",
             rs="Cortex RS", fsi="Cortex FSI")
C = {"healthy": "#257de0", "pd": "#f47230"}; INK, GRID = "#222222", "#dddddd"
DATA = pv.ROOT / "data/p1_validation_runs"; FIG = pv.ROOT / "results/phase1/figures"
FIG.mkdir(parents=True, exist_ok=True)


def fooof_has_peak(f, P):
    from fooof import FOOOF
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed",
               verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    return bool(pk.size and np.any((pk[:, 0] >= 7) & (pk[:, 0] <= 35))), float(fm.r_squared_)


net = nw.Network()
inst = ss.stack_instances(SEEDS)
out = {}
for state, pd in (("healthy", 0.0), ("pd", 1.0)):
    prm = np.stack([nw.params_array(pd=pd)] * len(SEEDS))
    st, ij = net.init(inst, prm)
    t0 = time.time()
    st, counts, lfp, neur = net.run(st, ij, prm, T_MS, jax.random.PRNGKey(0), record_neurons=True)
    counts, lfp, neur = np.asarray(counts), np.asarray(lfp), np.asarray(neur)
    wall = time.time() - t0
    rates = counts[:, BURN:].sum(1) / 10 / ((T_MS - BURN) / 1000)          # (seeds, 8)
    f, P = q.welch_psd(lfp[:, BURN:])
    fg, Pg = q.welch_psd(counts[:, BURN:, POPS.index("gpi")].astype(float) * 1000.0)
    peaks = [fooof_has_peak(f, P[i]) for i in range(len(SEEDS))]
    out[state] = dict(rates=rates, f=f, P=P, Pg=Pg, fg=fg, peaks=peaks, wall=wall, neur=neur, lfp=lfp)
    meta = pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS[0], params={"pd": pd},
                                extra={"seeds": SEEDS, "T_ms": T_MS, "device": str(jax.devices()[0])},
                                require_clean=not DEV)
    fpath = DATA / f"p1_2_jax_{state}.npz"
    np.savez_compressed(fpath, counts=counts, lfp=lfp, neurons_first_seed=neur[0], seeds=SEEDS,
                        pops=np.array(POPS), meta=json.dumps(meta))
    pv.write_json(fpath.with_suffix(".json"), meta)
    print(f"{state:8s} {wall:5.1f} s  " + "  ".join(f"{p} {rates[:, i].mean():.1f}" for i, p in enumerate(POPS)))

# ---------------- gates
H, D = out["healthy"], out["pd"]
mH, mD = H["rates"].mean(0), D["rates"].mean(0)
g1 = {}
for state, m in (("healthy", mH), ("pd", mD)):
    for i, p in enumerate(POPS):
        r = REF["states"][state][p]["mean"]
        ok = abs(m[i] - r) <= 0.5 if r < 1 else 0.5 * r <= m[i] <= 1.5 * r
        g1[f"{state}/{p}"] = {"jax": round(float(m[i]), 3), "ref": round(r, 3), "PASS": bool(ok)}
ix = POPS.index
g2 = {"stn_up": bool(mD[ix("stn")] > mH[ix("stn")]), "gpi_up": bool(mD[ix("gpi")] > mH[ix("gpi")]),
      "d2_up": bool(mD[ix("d2")] > mH[ix("d2")]), "gpe_down": bool(mD[ix("gpe")] < mH[ix("gpe")])}
bg = [ix(p) for p in ("stn", "gpe", "gpi", "d2", "d1")]
g3 = {"max_bg_mean_healthy": float(mH[bg].max()), "max_bg_mean_pd": float(mD[bg].max()),
      "below_40": bool(mH[bg].max() < 40 and mD[bg].max() < 40),
      "note": "descriptive only (CHANGE_LOG 1.2-C3): authors' code itself gives healthy GPe ~40.5"}
bpH, bpD = q.band_power(H["f"], H["P"], (7, 35)), q.band_power(D["f"], D["P"], (7, 35))
g4 = {"ratio_of_means": float(bpD.mean() / bpH.mean()), "per_seed_ratio_min": float((bpD / bpH).min()),
      "PASS": bool(bpD.mean() / bpH.mean() >= 2)}
nH, nD = sum(p for p, _ in H["peaks"]), sum(p for p, _ in D["peaks"])
g5 = {"pd_seeds_with_peak": int(nD), "healthy_seeds_with_peak": int(nH),
      "pd_peak_freq_hz": float(q.peak_freq(D["f"], D["P"].mean(0), (7, 35))),
      "fooof_r2_median": float(np.median([r for _, r in H["peaks"] + D["peaks"]])),
      "PASS": bool(nD >= 8 and nH <= 2)}
gates = {"G1_rates_vs_reference": {"detail": g1, "PASS": all(v["PASS"] for v in g1.values())},
         "G2_direction": {**g2, "PASS": all(g2.values())},
         "G4_band_power_ratio": g4, "G5_peak_only_in_pd": g5}
descriptive = {"bg_below_40 (paper text)": g3, "healthy_stn_rate_hz (paper text 2-10)": float(mH[ix("stn")]),
               "gpi_spike_peak_pd_hz": float(q.peak_freq(D["fg"], D["Pg"].mean(0), (7, 35))),
               "wall_s": {"healthy": H["wall"], "pd": D["wall"]}}

# ---------------- figure: rates vs reference
fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(POPS)); w = 0.2
for j, (state, m) in enumerate((("healthy", mH), ("pd", mD))):
    ref_m = [REF["states"][state][p]["mean"] for p in POPS]
    lab = "Healthy" if state == "healthy" else "PD"
    ax.bar(x + (2 * j - 1.5) * w, ref_m, w * 0.9, color=C[state], alpha=0.35, label=f"{lab}, reference")
    ax.bar(x + (2 * j - 0.5) * w, m, w * 0.9, color=C[state], label=f"{lab}, JAX")
ax.set_xticks(x, [NAMES[p] for p in POPS], fontsize=8); ax.set_ylabel("Firing rate (spikes/s)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, ncol=4); fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"network_rates.{ext}", dpi=300)
plt.close(fig)

# ---------------- figure: rasters (first seed, 1 s window)
w1 = T_MS; w0 = T_MS - 1000          # last second of the run
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, state in zip(axes, ("healthy", "pd")):
    nr = out[state]["neur"][0, w0:w1]                                 # (ms, 8, 10)
    for i, p in enumerate(POPS):
        for j in range(10):
            t = np.flatnonzero(nr[:, i, j])
            ax.plot(t, np.full(t.size, i * 11 + j), "|", ms=3, color=C[state])
    ax.set_title("Healthy" if state == "healthy" else "Parkinsonian (PD)", fontsize=10, color=INK)
    ax.set_xlabel("Time (ms)"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks([i * 11 + 4.5 for i in range(len(POPS))], [NAMES[p] for p in POPS], fontsize=8)
axes[0].invert_yaxis(); fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"network_rasters.{ext}", dpi=300)
plt.close(fig)

# ---------------- figure: spectra (LFP proxy and GPi spikes)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (key, fk, title) in zip(axes, (("P", "f", "STN LFP proxy"), ("Pg", "fg", "GPi population spikes"))):
    for state in ("healthy", "pd"):
        f, Pm = out[state][fk], out[state][key]
        m = (f >= 1) & (f <= 100)
        ax.semilogy(f[m], Pm.mean(0)[m], color=C[state], lw=2, label="Healthy" if state == "healthy" else "PD")
        ax.fill_between(f[m], Pm.min(0)[m], Pm.max(0)[m], color=C[state], alpha=0.15, lw=0)
    ax.axvspan(7, 35, color="#999999", alpha=0.08, lw=0)
    ax.set_title(title, fontsize=10, color=INK); ax.set_xlabel("Frequency (Hz)")
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Power (a.u.)"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"network_spectra.{ext}", dpi=300)
plt.close(fig)

summary = {"gates": gates, "descriptive": descriptive,
           "PASS": all(g["PASS"] for g in gates.values()),
           "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS[0], params={},
                                              extra={"reference_rates_sha256": pv.sha256(pv.ROOT / "configs/phase1_reference_rates.json")},
                                              require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase1/metrics/network_check.json", summary)
for k, g in gates.items():
    print(f"{k:24s} {'PASS' if g['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")
