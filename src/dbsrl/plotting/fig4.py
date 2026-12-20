"""Fig 4. Controller performance on the 150 test patients (H2). A beta reduction vs stimulation energy (median and 95%
CI; patients as faint points); B paired differences in return, posterior-conditioned RL minus each comparator (median,
95% bootstrap CI, Holm p over 7); C per-patient return by controller. RL controllers pooled over seeds ('all')."""
import numpy as np
import matplotlib.pyplot as plt

from .common import ROOT
from .style import W2, CCOL, CLABEL, CSHORT, CONTROLLERS, letter

PHASES = (5, 6, 7)
TR = ["none", "continuous", "single", "dual", "pi"]          # job encoding of scripts/p5_4c_sanity_r2.py (controller index)


def _traces(ctx):
    """Development patient index 0, episode 0, tuned baselines (Phase 5.4, round 2): beta power and amplitude per 100 ms."""
    out = {}
    for f in sorted((ROOT / "data/p5_sanity_r2").glob("batch_*.npz")):
        z = ctx.data(str(f.relative_to(ROOT)), 5); J = z["jobs"]
        for i, (c, p, e) in enumerate(J):
            if int(p) == 0 and int(e) == 0 and TR[int(c)] not in out:
                out[TR[int(c)]] = (z["pb"][i].copy(), z["a"][i].copy())
        if len(out) == len(TR):
            break
    return out


def _f(x):
    return float(x) if x not in ("", None) else np.nan


def make(ctx):
    S = [r for r in ctx.csv("results/phase7/tables/test_scores_per_patient.csv") if r["seed"] in ("", "all")]
    sec = {r["controller"]: r for r in ctx.csv("results/phase7/tables/secondary_metrics.csv")}
    H2 = [r for r in ctx.csv("results/phase7/tables/statistics_all.csv") if r["hypothesis"] == "H2"]
    n = len({r["patient_id"] for r in S})
    fig = plt.figure(figsize=(W2, 8.4), layout="constrained")
    top, bot, trc = fig.subfigures(3, 1, height_ratios=[1.15, 1, 0.85])
    axA, axB = top.subplots(1, 2, width_ratios=[1, 1.15])

    for c in CONTROLLERS:
        rr = [r for r in S if r["controller"] == c]
        axA.scatter([_f(r["energy_rel_continuous"]) for r in rr], [100 * _f(r["beta_reduction"]) for r in rr],
                    s=3, color=CCOL[c], alpha=0.18, lw=0)
    for c in CONTROLLERS:
        s = sec[c]
        x, y = _f(s["energy_rel_continuous_median"]), 100 * _f(s["beta_reduction_median"])
        axA.errorbar(x, y, xerr=[[x - _f(s["energy_rel_continuous_ci95_lo"])], [_f(s["energy_rel_continuous_ci95_hi"]) - x]],
                     yerr=[[y - 100 * _f(s["beta_reduction_ci95_lo"])], [100 * _f(s["beta_reduction_ci95_hi"]) - y]],
                     fmt="o", ms=5 if c == "post_cond" else 4, color=CCOL[c], mec="black", mew=0.4, elinewidth=0.8,
                     label=CLABEL[c], zorder=3)
    axA.set_xlabel("Stimulation energy (relative to continuous DBS)"); axA.set_ylabel("Beta-power reduction (%)")
    axA.legend(loc="lower right", fontsize=6, handletextpad=0.2, labelspacing=0.25)
    axA.set_title(f"Suppression vs energy, {n} test patients"); letter(axA, "A", dx=-0.13)

    comp = [r["comparison"].split(" vs ")[1] for r in H2]
    y = np.arange(len(H2))[::-1]
    for yi, r, c in zip(y, H2, comp):
        m, lo, hi = _f(r["median_difference"]), _f(r["ci95_lo"]), _f(r["ci95_hi"])
        axB.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=CCOL[c], mec="black", mew=0.4, elinewidth=1.0)
        axB.text(1.02, yi, f"p {_f(r['p_holm']):.2g}", transform=axB.get_yaxis_transform(), va="center", fontsize=6.5)
    axB.axvline(0, color="black", lw=0.6, ls="--")
    axB.set_yticks(y, [CLABEL[c] for c in comp]); axB.set_xlabel("Paired difference in return (median, 95% CI)")
    axB.set_title("Post.-cond. RL minus comparator", pad=10); letter(axB, "B", dx=-0.62)
    axB.text(0.98, 1.0, "posterior-conditioned better →", transform=axB.transAxes, ha="right", va="bottom", fontsize=6.5, color="#555555")

    axC = bot.subplots()
    data = [[_f(r["mean_return"]) for r in S if r["controller"] == c] for c in CONTROLLERS]
    bp = axC.boxplot(data, positions=range(len(CONTROLLERS)), widths=0.55, showfliers=False, patch_artist=True,
                     medianprops={"color": "black", "lw": 1.0}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
    rng = np.random.default_rng(0)                                # jitter only (display)
    for i, (b, c, d) in enumerate(zip(bp["boxes"], CONTROLLERS, data)):
        b.set_facecolor(CCOL[c]); b.set_alpha(0.55); b.set_linewidth(0.6)
        axC.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=2.5, color="black", alpha=0.35, lw=0, zorder=3)
    axC.set_xticks(range(len(CONTROLLERS)), [CSHORT[c] for c in CONTROLLERS], fontsize=6.5)
    axC.set_ylabel("Mean episode return (per patient)")
    axC.set_title("Pre-registered return per test patient (higher is better)"); letter(axC, "C", dx=-0.06)
    tr = _traces(ctx); aD, aE = trc.subplots(1, 2)
    win = slice(100, 200)                                         # 10-20 s of the 30 s episode (display window)
    for c in ("none", "continuous", "single"):
        if c in tr:
            pb, a = tr[c]; t = np.arange(1, len(pb) + 1)[win] * 0.1
            aD.plot(t, pb[win], color=CCOL[c], lw=0.9, label=CLABEL[c]); aE.step(t, a[win], where="post", color=CCOL[c], lw=0.9)
    aD.set_xlabel("Time (s)"); aD.set_ylabel("Beta band power (a.u.)"); aD.legend(fontsize=6, loc="upper right", ncol=3)
    aD.set_ylim(top=aD.get_ylim()[1] * 1.25)
    aD.set_title("Example: development patient P000, 10 s, tuned baselines"); letter(aD, "D", dx=-0.13)
    aE.set_xlabel("Time (s)"); aE.set_ylabel("Amplitude (fraction of max)"); aE.set_title("Stimulation amplitude")
    letter(aE, "E", dx=-0.17)
    return fig
