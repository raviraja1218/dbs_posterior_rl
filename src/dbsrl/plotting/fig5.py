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
    ranked = sorted(sob, key=lambda r: float(r["ST"]))
    side = {r["parameter"]: (5 if i % 2 == 0 else -5) for i, r in enumerate(ranked)}
    for r in sob:
        x = float(ident[r["parameter"]]["median_shrinkage_OFF"]); y = float(r["ST"]); e = float(r["ST_ci95_halfwidth"])
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=OI["blue"] if x >= 0.5 else OI["vermillion"], mec="black",
                    mew=0.4, elinewidth=0.7, capsize=1.5)
        dx = side[r["parameter"]]
        ax.annotate(PLABEL[r["parameter"]], (x, y), xytext=(dx, 2), textcoords="offset points", fontsize=7,
                    ha="left" if dx > 0 else "right", va="bottom")
    ax.axvline(0.5, color="black", lw=0.6, ls="--"); ax.axhline(0.1, color="black", lw=0.6, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(min(0, min(float(r["ST"]) - float(r["ST_ci95_halfwidth"]) for r in sob)), ymax)
    ax.set_xlabel("Identifiability: median posterior shrinkage (threshold 0.5)")
    ax.set_ylabel(r"Control relevance: total Sobol index $S_T$ (threshold 0.1)")
    ax.text(0.99, 0.99, "identifiable and relevant", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#555555")
    ax.text(0.01, 0.99, "relevant, not identifiable", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="#555555")
    ax.set_title("Which patient settings matter for control, and can they be inferred? (H3)")
    return fig
