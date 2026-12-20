"""S3 Fig. GPU throughput (Phase 1.5): networks simulated per second of wall time vs batch size, with the throughput
needed for the 100,000-item simulation bank at 5 s and 3 s per item; peak GPU memory."""
import matplotlib.pyplot as plt

from .style import W1, OI, letter

PHASES = (1,)


def make(ctx):
    T = ctx.json("results/phase1/metrics/throughput.json"); rows = T["rows"]; g = T["gate_T1"]
    bs = [r["batch"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 2.4), layout="constrained")
    a.plot(bs, [r["throughput_net_s_per_s"] for r in rows], "o-", color=OI["blue"], ms=3)
    a.axhline(g["needed_5s"], color=OI["vermillion"], ls="--", lw=0.7, label="needed (5 s items)")
    a.axhline(g["needed_3s"], color=OI["orange"], ls=":", lw=0.8, label="needed (3 s items)")
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("Batch size (networks)")
    a.set_ylabel("Simulated s per wall s"); a.legend(loc="center right", fontsize=6); a.set_title("Throughput (RTX 4050)")
    letter(a, "A", dx=-0.3)
    b.plot(bs, [r["peak_gpu_gb"] for r in rows], "o-", color=OI["green"], ms=3)
    b.set_xscale("log", base=2); b.set_xlabel("Batch size (networks)"); b.set_ylabel("Peak GPU memory (GB)")
    b.set_title("Memory"); letter(b, "B", dx=-0.3)
    return fig
