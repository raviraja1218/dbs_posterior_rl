"""S4 Fig. Prior and simulation bank (Phase 2). A the 50 development patients' parameters (OFF) in the prior's unit
space (prior = uniform on [0, 1] for every parameter); B validity of the 200,000-item simulation bank by stage."""
import numpy as np
import matplotlib.pyplot as plt

from dbsrl.cohort.prior import Prior
from .style import W2, OI, PLABEL, letter

PHASES = (2,)


def make(ctx):
    D = ctx.data("data/p2_cohort/dev/cohort_dev.npz", 2)
    V = ctx.csv("results/phase2/metrics/bank_validity_by_stage.csv")
    pr = Prior(); names = list(pr.names)
    U = pr.to_unit(D["theta_off"].astype(np.float64))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.8), layout="constrained", width_ratios=[1.6, 1])
    rng = np.random.default_rng(0)
    for j, n in enumerate(names):
        a.scatter(np.full(len(U), j) + rng.uniform(-0.15, 0.15, len(U)), U[:, j], s=4, color=OI["blue"], alpha=0.7, lw=0)
    a.axhspan(0, 1, color="#f2f2f2", zorder=0); a.set_ylim(-0.03, 1.03)
    a.set_xticks(range(len(names)), [PLABEL[n] for n in names], fontsize=6.5, rotation=35, ha="right", rotation_mode="anchor")
    a.set_ylabel("Unit space (prior = U[0, 1])"); a.set_title(f"Development patients (n {len(U)}, OFF) within the prior")
    letter(a, "A", dx=-0.08)
    st = [r["stage"] for r in V]; x = np.arange(len(V)); w = 0.25
    for k, (col, lab, c) in enumerate((("valid_rate", "valid", OI["blue"]), ("physiological_rate", "physiological", OI["green"]),
                                         ("spectral_ok_rate", "spectral OK", OI["orange"]))):
        b.bar(x + (k - 1) * w, [float(r[col]) for r in V], width=w, color=c, label=lab)
    b.set_xticks(x, [f"stage {s}\n(n {int(r['n_items']):,})" for s, r in zip(st, V)], fontsize=6.5)
    b.set_ylim(0, 1.15); b.set_ylabel("Share of items"); b.legend(loc="upper center", ncol=3, fontsize=6)
    b.set_title("Simulation bank validity"); letter(b, "B", dx=-0.2)
    return fig
