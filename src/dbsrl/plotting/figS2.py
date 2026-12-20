"""S2 Fig. Numerical checks (Phase 1.4): A firing rates at dt = 0.01 vs 0.005 ms; B change in beta power when dt is
halved (95% CI); C rates in the JAX simulator vs an independent Brian2 implementation."""
import matplotlib.pyplot as plt

from .style import W2, OI, letter

PHASES = (1,)


def make(ctx):
    g = ctx.json("results/phase1/metrics/numerics_check.json")["gates"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.5), layout="constrained", width_ratios=[1, 0.8, 1])
    for st, col in (("healthy", OI["blue"]), ("pd", OI["vermillion"])):
        pts = [(v["dt_0.01"], v["dt_0.005"]) for k, v in g["A1_dt_rates"]["detail"].items() if k.startswith(st + "/")]
        a.scatter(*zip(*pts), s=10, color=col, edgecolor="black", lw=0.3, label="healthy" if st == "healthy" else "PD")
    m = max(max(v["dt_0.01"], v["dt_0.005"]) for v in g["A1_dt_rates"]["detail"].values()) * 1.08
    a.plot([0, m], [0, m], color="#777777", ls="--", lw=0.6); a.set_xlim(0, m); a.set_ylim(0, m); a.set_aspect("equal")
    a.set_xlabel("Rate, dt 0.01 ms (Hz)"); a.set_ylabel("Rate, dt 0.005 ms (Hz)"); a.legend(loc="upper left")
    a.set_title("Time-step halving"); letter(a, "A", dx=-0.3)
    A2 = g["A2_dt_beta_power"]
    for i, st in enumerate(("healthy", "pd")):
        v = A2[st]; lo, hi = v["ci95"]
        b.errorbar(i, v["change_pct"], yerr=[[v["change_pct"] - lo], [hi - v["change_pct"]]], fmt="o", ms=4,
                   color=[OI["blue"], OI["vermillion"]][i], mec="black", mew=0.4, capsize=2)
    b.axhline(0, color="#777777", lw=0.6); b.set_xticks([0, 1], ["healthy", "PD"]); b.set_xlim(-0.6, 1.6)
    b.set_ylabel("Beta power change (%)"); b.set_title("Beta power, dt halved"); letter(b, "B", dx=-0.35)
    B1 = g["B1_brian2_rates"]["detail"]
    c.scatter([v["brian2"] for v in B1.values()], [v["jax"] for v in B1.values()], s=10, color=OI["green"], edgecolor="black", lw=0.3)
    m = max(max(v["brian2"], v["jax"]) for v in B1.values()) * 1.1
    c.plot([0, m], [0, m], color="#777777", ls="--", lw=0.6); c.set_xlim(0, m); c.set_ylim(0, m); c.set_aspect("equal")
    c.set_xlabel("Brian2 (Hz)"); c.set_ylabel("JAX (Hz)"); c.set_title("Independent Brian2 run (PD)"); letter(c, "C", dx=-0.3)
    return fig
