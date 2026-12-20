"""Fig 5. Identifiability x control-relevance map (H3): x = median posterior shrinkage (development patients, OFF,
Phase 4); y = total Sobol index of the posterior-conditioned controller's return (Phase 7, 95% CI)."""
import matplotlib.pyplot as plt

from .style import W1, OI, PLABEL, letter

PHASES = (4, 7)


def make(ctx):
    sob = ctx.csv("results/phase7/tables/sobol_H3.csv")
    ident = {r["parameter"]: r for r in ctx.csv("results/phase4/tables/identifiability_H1.csv")}
    fig, ax = plt.subplots(figsize=(W1, 3.9), layout="constrained")
    ax.axvspan(0.5, 1.0, color=OI["sky"], alpha=0.10, lw=0); ax.axhspan(0.1, 10, color=OI["orange"], alpha=0.08, lw=0)
    ymax = max(float(r["ST"]) + float(r["ST_ci95_halfwidth"]) for r in sob) * 1.08
    pts = [(r["parameter"], float(ident[r["parameter"]]["median_shrinkage_OFF"]), float(r["ST"]), float(r["ST_ci95_halfwidth"])) for r in sob]
    last = {1: [], -1: []}                                        # labels alternate above/below in x order; leader lines
    for i, (p, x, y, e) in enumerate(sorted(pts, key=lambda t: t[1])):
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=OI["blue"] if x >= 0.5 else OI["vermillion"], mec="black",
                    mew=0.4, elinewidth=0.7, capsize=1.5)
        side = 1 if i % 2 == 0 else -1
        dy = 14 + 18 * sum(1 for px in last[side] if abs(x - px) < 0.12)
        last[side].append(x)
        ax.annotate(PLABEL[p], (x, y + side * e), xytext=(0, side * dy), textcoords="offset points", fontsize=7,
                    ha="center", va="bottom" if side > 0 else "top", arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#777777"})
    ax.axvline(0.5, color="black", lw=0.6, ls="--"); ax.axhline(0.1, color="black", lw=0.6, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(min(0, min(float(r["ST"]) - float(r["ST_ci95_halfwidth"]) for r in sob)), ymax)
    ax.set_xlabel("Identifiability: median posterior shrinkage (threshold 0.5)")
    ax.set_ylabel(r"Control relevance: total Sobol index $S_T$ (threshold 0.1)")
    ax.text(0.99, 0.99, "identifiable and relevant", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#555555")
    ax.text(0.01, 0.99, "relevant, not identifiable", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="#555555")
    ax.set_title("Which patient settings matter for control, and can they be inferred? (H3)")
    return fig
