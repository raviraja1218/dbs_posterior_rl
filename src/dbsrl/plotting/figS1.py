"""S1 Fig. Single-neuron validation (Phase 1.1): mean absolute relative error (MARE) of f-I curves against the
reference implementation per cell type (target <= 0.10), and rheobase, JAX vs reference."""
import numpy as np
import matplotlib.pyplot as plt

from .style import W1, OI, letter

PHASES = (1,)


def make(ctx):
    n = ctx.json("results/phase1/metrics/neuron_check.json")["conditions"]
    ks = list(n); x = np.arange(len(ks))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 2.4), layout="constrained")
    a.bar(x, [n[k]["mare"] for k in ks], color=OI["blue"], width=0.6)
    a.scatter(x, [n[k]["mare"] for k in ks], color=OI["blue"], s=8, zorder=3); a.axhline(0.10, color="black", ls="--", lw=0.6)
    a.text(len(ks) - 0.5, 0.101, "target 0.10", ha="right", va="bottom", fontsize=6.5)
    NM = {"th": "Th", "stn": "STN", "gpe": "GPe", "gpi": "GPi", "str_healthy": "Str\nhealthy", "str_pd": "Str\nPD",
          "ctx_rs": "Ctx\nRS", "ctx_fsi": "Ctx\nFSI"}
    a.set_xticks(x, [NM.get(k, k) for k in ks], fontsize=6); a.set_ylim(0, 0.12); a.set_ylabel("f-I MARE")
    a.set_title("f-I curves vs reference"); letter(a, "A", dx=-0.25)
    r = [n[k]["rheobase_ref_uA"] for k in ks]; j = [n[k]["rheobase_jax_uA"] for k in ks]
    b.scatter(r, j, s=12, color=OI["vermillion"], edgecolor="black", lw=0.3)
    lo, hi = min(r + j) - 1, max(r + j) + 1
    b.plot([lo, hi], [lo, hi], color="#777777", ls="--", lw=0.6); b.set_xlim(lo, hi); b.set_ylim(lo, hi); b.set_aspect("equal")
    b.set_xlabel("Reference rheobase (µA/cm²)"); b.set_ylabel("JAX rheobase (µA/cm²)"); b.set_title("Rheobase")
    letter(b, "B", dx=-0.3)
    return fig
