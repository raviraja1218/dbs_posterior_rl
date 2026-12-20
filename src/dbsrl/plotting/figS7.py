"""S7 Fig. Reinforcement-learning training (Phase 6). A mean-field pilot learning curve of the chosen setting
(3 seeds) with random and continuous references; B-D spiking training: mean development-patient return at each
evaluation for each seed of the nominal, prior-randomised and posterior-conditioned controllers, with continuous DBS."""
import matplotlib.pyplot as plt

from .style import W2, CCOL, CLABEL, OI, letter

PHASES = (6,)
POL = ["nominal", "prior_rand", "post_cond"]


def make(ctx):
    pil = ctx.json("results/phase6/metrics/pilot.json")
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.5), layout="constrained", sharey=False)
    a = axs[0]
    for s in pil["chosen_seeds"]:
        c = s["curve"]; a.plot([p[0] / 1e3 for p in c], [p[1] for p in c], color=OI["blue"], lw=0.8)
    a.axhline(pil["reference_random"], color="#999999", ls=":", lw=0.8, label="random")
    a.axhline(pil["reference_continuous_0.15"], color="black", ls="--", lw=0.7, label="continuous")
    a.set_xlabel("Transitions (×1,000)"); a.set_ylabel("Return"); a.legend(fontsize=6, loc="center right")
    a.set_title("Mean-field pilot"); letter(a, "A", dx=-0.3)
    for ax, p, L in zip(axs[1:], POL, "BCD"):
        T = ctx.json(f"results/phase6/metrics/train_{p}.json")
        for k, (sd, v) in enumerate(T["seeds"].items()):
            ev = v["evals"]
            ax.plot([e["transitions"] / 1e6 for e in ev], [e["mean"] for e in ev], color=CCOL[p], lw=0.8,
                    alpha=[1, 0.7, 0.45][k % 3], label=f"seed {sd}")
        ax.axhline(T["continuous_reference"], color="black", ls="--", lw=0.7, label="continuous")
        ax.set_xlabel("Transitions (millions)"); ax.set_title(CLABEL[p], fontsize=7); letter(ax, L, dx=-0.25)
    axs[1].legend(fontsize=5.5, loc="lower right")
    return fig
