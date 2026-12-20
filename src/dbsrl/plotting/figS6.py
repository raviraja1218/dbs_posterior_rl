"""S6 Fig. Posterior predictive checks. A per-patient median log-spectral distance (LSD) of posterior-predictive
simulations to the recording: virtual development patients (Phase 4.3) and real hemispheres (Phase 8.4), with the
pre-registered limit; B real MedOff spectra (aligned) over the virtual cohort's 5-95% band; C posterior vs prior LSD
per real hemisphere."""
import numpy as np
import matplotlib.pyplot as plt

from .style import W2, OI, letter

PHASES = (3, 4, 8)


def make(ctx):
    v = ctx.csv("results/phase4/tables/ppc_per_patient.csv"); r = ctx.csv("results/phase8/tables/real_ppc.csv")
    lim = ctx.json("results/phase8/metrics/real_ppc.json")["limit"]
    C = ctx.data("data/p3_features/cohort_features.npz", 3); DL = C["dev_L_off"]
    Z = ctx.data("data/p8_features/real_features.npz", 8); keys = [str(k) for k in Z["keys"]]; L = Z["L"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.7), layout="constrained", width_ratios=[1.1, 1.2, 1])
    vv = [float(x["median_lsd_posterior"]) for x in v]; rr = [float(x["median_lsd_posterior"]) for x in r]
    bins = np.linspace(0, max(vv + rr + [lim]) * 1.05, 30)
    a.hist(vv, bins=bins, color=OI["blue"], alpha=0.8, label=f"virtual patients (n {len(vv)})")
    a.hist(rr, bins=bins, color=OI["vermillion"], alpha=0.8, label=f"real hemispheres (n {len(rr)})")
    a.axvline(lim, color="black", ls="--", lw=0.7, label=f"limit {lim:.3f}")
    a.set_xlabel("Median LSD (log10 units)"); a.set_ylabel("Count"); a.legend(fontsize=6)
    a.set_title("Posterior predictive distance"); letter(a, "A", dx=-0.2)
    f = np.arange(1, 101)
    b.fill_between(f, *np.percentile(DL, [5, 95], 0), color="#cccccc", lw=0, label="virtual cohort 5-95%")
    for i, k in enumerate(keys):
        if k.endswith("MedOff"):
            b.plot(f, L[i], color=OI["vermillion"], lw=0.4, alpha=0.6)
    b.plot([], [], color=OI["vermillion"], lw=0.8, label="real MedOff hemispheres")
    b.set_xscale("log"); b.set_xticks([1, 10, 100], ["1", "10", "100"])
    b.set_xlabel("Frequency (Hz)"); b.set_ylabel("log10 power (aligned)"); b.legend(fontsize=6, loc="lower left")
    b.set_title("Real spectra vs virtual cohort"); letter(b, "B", dx=-0.2)
    po = [float(x["median_lsd_posterior"]) for x in r]; pr = [float(x["median_lsd_prior"]) for x in r]
    c.scatter(pr, po, s=10, color=OI["vermillion"], edgecolor="black", lw=0.3)
    m = max(po + pr) * 1.05; c.plot([0, m], [0, m], color="#777777", ls="--", lw=0.6)
    c.set_xlim(0, m); c.set_ylim(0, m); c.set_aspect("equal")
    c.set_xlabel("Prior-predictive LSD"); c.set_ylabel("Posterior-predictive LSD")
    c.set_title("Real hemispheres"); letter(c, "C", dx=-0.3)
    return fig
