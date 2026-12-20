"""S5 Fig. Features of the 60 s device recordings (locked Phase 3 pipeline), 50 development patients, OFF vs ON:
the six spectral and burst features, and the FOOOF fit quality (R², with the pre-registered 0.90 target)."""
import numpy as np
import matplotlib.pyplot as plt

from .style import W2, OI, letter

PHASES = (3,)
LAB = {"beta_peak_power": "Beta peak power", "beta_peak_freq": "Beta peak frequency (Hz)",
       "aperiodic_exponent": "Aperiodic exponent", "aperiodic_offset": "Aperiodic offset",
       "burst_rate_hz": "Burst rate (Hz)", "burst_mean_dur_ms": "Mean burst duration (ms)"}


def make(ctx):
    C = ctx.data("data/p3_features/cohort_features.npz", 3)
    feats = [str(f) for f in C["features"]]
    fig, axs = plt.subplots(2, 4, figsize=(W2, 3.8), layout="constrained")
    for ax, (j, f) in zip(axs.ravel(), enumerate(feats)):
        a, b = C["dev_F_off"][:, j], C["dev_F_on"][:, j]
        bins = np.histogram_bin_edges(np.r_[a, b][np.isfinite(np.r_[a, b])], 15)
        ax.hist(a, bins=bins, color=OI["vermillion"], alpha=0.6, label="OFF"); ax.hist(b, bins=bins, color=OI["blue"], alpha=0.6, label="ON")
        ax.set_xlabel(LAB.get(f, f), fontsize=7)
    axs[0, 0].legend(fontsize=6); axs[0, 0].set_ylabel("Patients"); axs[1, 0].set_ylabel("Patients")
    ax = axs.ravel()[len(feats)]
    r = np.r_[C["dev_r2_off"], C["dev_r2_on"]]
    ax.hist(r, bins=15, color=OI["grey"]); ax.axvline(0.9, color="black", ls="--", lw=0.6)
    ax.set_xlabel("FOOOF R² (target 0.90)", fontsize=7)
    for ax in axs.ravel()[len(feats) + 1:]:
        ax.axis("off")
    letter(axs[0, 0], "A", dx=-0.3); letter(axs.ravel()[len(feats)], "B", dx=-0.3)
    return fig
