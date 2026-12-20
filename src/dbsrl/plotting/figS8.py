"""S8 Fig. All ablations (Phase 7.3): median change in return vs the main result (95% CI) for every ablation and
controller, including the reward-weight variants (lambda 0.25 and 1.0)."""
import numpy as np
import matplotlib.pyplot as plt

from .style import W2, CCOL, CLABEL, CONTROLLERS, letter

PHASES = (7,)


def make(ctx):
    ab = ctx.json("results/phase7/metrics/ablations.json")["summary"]
    groups = list(dict.fromkeys(k.split("|")[0] for k in ab))
    fig, ax = plt.subplots(figsize=(W2, 6.2), layout="constrained")
    y, ticks, labs = 0, [], []
    for g in groups:
        cs = [c for c in CONTROLLERS if f"{g}|{c}" in ab]
        for c in cs:
            s = ab[f"{g}|{c}"]; m = s["median_delta"]; lo, hi = s["ci95"]
            ax.errorbar(m, -y, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=CCOL[c], mec="black", mew=0.4, elinewidth=0.9)
            ticks.append(-y); labs.append(f"{g.replace('lambda_', 'λ = ').replace('_', ' ')} · {CLABEL[c]}"); y += 1
        y += 0.6
    ax.axvline(0, color="black", lw=0.6, ls="--")
    ax.set_yticks(ticks, labs, fontsize=6); ax.set_xlabel("Change in return vs main result (median, 95% CI)")
    ax.set_title("All ablations, test patients")
    return fig
