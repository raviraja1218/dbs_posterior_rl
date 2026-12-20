"""Fig 2. Simulator validation (Phase 1). A spike rasters, healthy vs parkinsonian (first seed, 10 cells per
population, 1 s); B LFP spectra, healthy vs PD (10 seeds; locked log-spectrum pipeline); C change in LFP beta power vs
DBS frequency, spiking network and mean-field model; D population firing rates: JAX vs the reference implementation
(ModelDB) and Brian2."""
import numpy as np
import matplotlib.pyplot as plt

from dbsrl.features import pipeline as fp
from .style import W2, OI, letter

PHASES = (1,)
SHOW = ["th", "stn", "gpe", "gpi"]


def make(ctx):
    H = ctx.data("data/p1_validation_runs/p1_2_jax_healthy.npz", 1); P = ctx.data("data/p1_validation_runs/p1_2_jax_pd.npz", 1)
    dbs = ctx.json("results/phase1/metrics/dbs_check.json"); mf = ctx.json("results/phase1/metrics/meanfield_check.json")
    net = ctx.json("results/phase1/metrics/network_check.json"); num = ctx.json("results/phase1/metrics/numerics_check.json")
    pops = [str(p) for p in H["pops"]]
    fig = plt.figure(figsize=(W2, 7.0), layout="constrained")
    sA, sBC, sD = fig.subfigures(3, 1, height_ratios=[1.25, 1, 1])
    axs = sA.subplots(1, 2, sharey=True)
    for ax, Z, lab in zip(axs, (H, P), ("Healthy", "Parkinsonian (pd = 1)")):
        N = Z["neurons_first_seed"]; t0 = N.shape[0] // 2; win = slice(t0, t0 + 1000); row = 0
        for k, p in enumerate(SHOW):
            j = pops.index(p)
            for c in range(N.shape[2]):
                ts = np.nonzero(N[win, j, c])[0]
                ax.vlines(ts / 1000, row + 0.1, row + 0.9, color=[OI["blue"], OI["vermillion"], OI["green"], OI["purple"]][k], lw=0.5)
                row += 1
            row += 1
        ax.set_yticks([5 + 11 * k for k in range(len(SHOW))], [{"th": "Th", "stn": "STN", "gpe": "GPe", "gpi": "GPi"}[p] for p in SHOW])
        ax.set_xlabel("Time (s)"); ax.set_title(lab)
    letter(axs[0], "A", dx=-0.08)
    aB, aC = sBC.subplots(1, 2)
    f = np.arange(1, 101)
    for Z, col, lab in ((H, OI["blue"], "healthy"), (P, OI["vermillion"], "PD")):
        L = np.array([fp.log_spectrum(x.astype(np.float64)) for x in Z["lfp"]])
        aB.fill_between(f, L.min(0), L.max(0), color=col, alpha=0.25, lw=0); aB.plot(f, np.median(L, 0), color=col, lw=1, label=lab)
    aB.axvspan(13, 30, color="#eeeeee", zorder=0); aB.set_xscale("log"); aB.set_xticks([1, 10, 100], ["1", "10", "100"])
    aB.set_xlabel("Frequency (Hz)"); aB.set_ylabel("LFP log10 power"); aB.legend(loc="lower left")
    aB.set_title(f"LFP spectra (10 seeds; PD/healthy beta ×{net['gates']['G4_band_power_ratio']['ratio_of_means']:.1f})")
    letter(aB, "B", dx=-0.17)
    d = dbs["descriptive"]
    aC.plot(d["sweep_hz"], d["lfp_change_mean_pct"], "o-", color="black", ms=3, label="spiking network (LFP)")
    mk = sorted(mf["descriptive"]["dbs_change_pct"], key=float)
    aC.plot([float(k) for k in mk], [mf["descriptive"]["dbs_change_pct"][k] for k in mk], "s--", color=OI["orange"], ms=3,
            label="mean-field model")
    aC.axhline(0, color="#777777", lw=0.6); aC.set_xlabel("DBS frequency (Hz)"); aC.set_ylabel("Change in beta power (%)")
    aC.legend(loc="lower left"); aC.set_title("DBS frequency dependence"); letter(aC, "C", dx=-0.17)
    aD, aE = sD.subplots(1, 2)
    G = net["gates"]["G1_rates_vs_reference"]["detail"]
    for st, col in (("healthy", OI["blue"]), ("pd", OI["vermillion"])):
        pts = [(v["ref"], v["jax"]) for k, v in G.items() if k.startswith(st + "/")]
        aD.scatter(*zip(*pts), s=10, color=col, label=st if st == "healthy" else "PD", edgecolor="black", lw=0.3)
    m = max(max(v["ref"], v["jax"]) for v in G.values()) * 1.08
    aD.plot([0, m], [0, m], color="#777777", ls="--", lw=0.6); aD.set_xlim(0, m); aD.set_ylim(0, m); aD.set_aspect("equal")
    aD.set_xlabel("Reference implementation (Hz)"); aD.set_ylabel("JAX simulator (Hz)"); aD.legend(loc="upper left")
    aD.set_title("Firing rates vs reference (8 populations)"); letter(aD, "D", dx=-0.3)
    B1 = num["gates"]["B1_brian2_rates"]["detail"]
    aE.scatter([v["brian2"] for v in B1.values()], [v["jax"] for v in B1.values()], s=10, color=OI["green"], edgecolor="black", lw=0.3)
    m = max(max(v["brian2"], v["jax"]) for v in B1.values()) * 1.08
    aE.plot([0, m], [0, m], color="#777777", ls="--", lw=0.6); aE.set_xlim(0, m); aE.set_ylim(0, m); aE.set_aspect("equal")
    b2 = num["gates"]["B2_brian2_peak_freq"]
    aE.set_xlabel("Brian2 (Hz)"); aE.set_ylabel("JAX simulator (Hz)")
    aE.set_title(f"Brian2 check (PD peak {b2['jax_hz']:.1f} vs {b2['brian2_hz']:.1f} Hz)"); letter(aE, "E", dx=-0.3)
    return fig
