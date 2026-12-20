"""Fig 6. A robustness to model mismatch (H4): drop in return from the spiking network to each test patient's
fitted mean-field model, per controller (median, 95% CI; patients as points); B ablations of the posterior-conditioned
controller (median change in return vs the main result, 95% CI; Phase 7.3)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import W2, CCOL, CLABEL, CONE, CONTROLLERS, OI, letter

PHASES = (7,)
ABL = [("no_posterior", "posterior input removed"), ("shrunken", "posterior shrunk to prior"),
       ("band_power_only", "band-power-only estimator"), ("no_aperiodic", "aperiodic features removed"),
       ("noise_artifact", "noise and artifacts added"), ("latency_25ms", "25 ms latency"), ("latency_50ms", "50 ms latency")]


def make(ctx):
    rb = ctx.json("results/phase7/metrics/robustness_H4.json"); rows = ctx.csv("results/phase7/tables/robustness_H4.csv")
    st = ctx.json("results/phase7/metrics/statistics.json")["H4"]
    ab = ctx.json("results/phase7/metrics/ablations.json")["summary"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(W2, 3.6), layout="constrained", width_ratios=[1.35, 1])
    cs = [c for c in CONTROLLERS if c in rb["summary"]]; rng = np.random.default_rng(0)
    for i, c in enumerate(cs):
        d = [float(r["drop"]) for r in rows if r["controller"] == c and r["fit_failure"] == "False"]
        axA.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d, s=2.5, color=CCOL[c], alpha=0.35, lw=0)
        s = rb["summary"][c]; m = s["median_drop"]; lo, hi = s["ci95"]
        axA.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=4.5, color=CCOL[c], mec="black", mew=0.5, elinewidth=1.0, zorder=3)
    axA.axhline(0, color="black", lw=0.6, ls="--")
    axA.set_xticks(range(len(cs)), [CONE[c] for c in cs], fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
    axA.set_ylabel("Drop in return, spiking → mean-field")
    axA.set_title(f"H4: post-cond minus nominal drop {st['median']:+.2f}, p {st['p']:.2g} (n {st['n']})")
    letter(axA, "A", dx=-0.1)
    y = np.arange(len(ABL))[::-1]
    for yi, (k, lab) in zip(y, ABL):
        s = ab[f"{k}|post_cond"]; m = s["median_delta"]; lo, hi = s["ci95"]
        axB.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=CCOL["post_cond"], mec="black", mew=0.4, elinewidth=1.0)
        if f"{k}|nominal" in ab:
            s2 = ab[f"{k}|nominal"]; m2 = s2["median_delta"]; l2, h2 = s2["ci95"]
            axB.errorbar(m2, yi - 0.25, xerr=[[m2 - l2], [h2 - m2]], fmt="s", ms=3, color=CCOL["nominal"], mec="black",
                         mew=0.4, elinewidth=0.8)
    hs = [Line2D([], [], marker="o", ls="-", ms=4, color=CCOL["post_cond"], mec="black", mew=0.4, label=CLABEL["post_cond"]),
          Line2D([], [], marker="s", ls="-", ms=3, color=CCOL["nominal"], mec="black", mew=0.4, label=CLABEL["nominal"])]
    axB.axvline(0, color="black", lw=0.6, ls="--")
    axB.set_yticks(y, [lab for _, lab in ABL], fontsize=6.5); axB.set_xlabel("Change in return vs main result\n(median, 95% CI)")
    axB.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=6.5); axB.set_title("Ablations (test patients)"); letter(axB, "B", dx=-0.75)
    return fig
