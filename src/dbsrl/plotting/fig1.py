"""Fig 1. Study design. A pipeline (simulator -> virtual cohort -> device recording -> posterior -> controllers ->
evaluation); B example device recording (development patient P000, OFF, 2 s); C its beta band-power stream, OFF vs ON;
D dopamine-loss parameter of the 50 development patients, OFF vs ON (cohort design, Phase 2)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .style import W2, OI, letter

PHASES = (2,)
STEPS = [("Spiking basal-ganglia\nnetwork (JAX)", "Phase 1"), ("200 virtual patients\n10 hidden settings", "Phase 2"),
         ("60 s device\nrecording", "Phases 2-3"), ("Posterior over\nsettings (NPE)", "Phases 3-4"),
         ("Controllers: continuous,\naDBS, RL variants", "Phases 5-6"), ("Test on 150 patients;\nreal-data check", "Phases 7-8")]


def make(ctx):
    D = ctx.data("data/p2_cohort/dev/cohort_dev.npz", 2)
    names = [str(n) for n in D["param_names"]]; pid = str(D["patient_id"][0])
    fig = plt.figure(figsize=(W2, 4.2), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[0.8, 1.5])
    ax = top.subplots(); ax.set_xlim(0, len(STEPS)); ax.set_ylim(0, 1); ax.axis("off")
    for i, (t, ph) in enumerate(STEPS):
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.22), 0.82, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#eaf3fb" if i != 3 else "#fde9dc", ec=OI["blue"] if i != 3 else OI["vermillion"], lw=0.8))
        ax.text(i + 0.47, 0.56, t, ha="center", va="center", fontsize=7)
        ax.text(i + 0.47, 0.10, ph, ha="center", va="center", fontsize=6.5, color="#555555")
        if i < len(STEPS) - 1:
            ax.annotate("", xy=(i + 1.06, 0.53), xytext=(i + 0.90, 0.53), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#333333"})
    letter(ax, "A", dx=0.0, dy=0.9)
    aB, aC, aD = bot.subplots(1, 3, width_ratios=[1.3, 1.1, 0.8])
    x = D["rec_off"][0][:2000]; t = np.arange(len(x)) / 1000
    aB.plot(t, x, color="black", lw=0.5); aB.set_xlabel("Time (s)"); aB.set_ylabel("Device recording (a.u.)")
    aB.set_title(f"Device recording, patient {pid} (OFF)"); letter(aB, "B", dx=-0.2)
    n = min(len(D["bp_t"]), D["bp_off"].shape[1])
    aC.plot(D["bp_t"][:n], D["bp_off"][0][:n], color=OI["vermillion"], lw=0.8, label="OFF")
    aC.plot(D["bp_t"][:n], D["bp_on"][0][:n], color=OI["blue"], lw=0.8, label="ON")
    aC.set_xlabel("Time (s)"); aC.set_ylabel("Beta band power (a.u.)"); aC.legend(loc="best")
    aC.set_title("Beta band-power stream"); letter(aC, "C", dx=-0.2)
    j = names.index("pd"); off, on = D["theta_off"][:, j], D["theta_on"][:, j]
    for a, b in zip(off, on):
        aD.plot([0, 1], [a, b], color="#bbbbbb", lw=0.5)
    aD.scatter(np.zeros_like(off), off, s=6, color=OI["vermillion"], zorder=3); aD.scatter(np.ones_like(on), on, s=6, color=OI["blue"], zorder=3)
    aD.set_xticks([0, 1], ["OFF", "ON"]); aD.set_xlim(-0.4, 1.4); aD.set_ylim(0, 1); aD.set_ylabel("Dopamine loss pd")
    aD.set_title(f"Cohort design (n {len(off)} dev)"); letter(aD, "D", dx=-0.35)
    return fig
