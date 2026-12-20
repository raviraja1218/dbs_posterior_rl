"""Fig 3. Inference and identifiability (H1). A example posteriors (first dev patient by ID, OFF; unit space);
B recovery of every parameter (dev, OFF); C calibration (ensemble coverage); D shrinkage per parameter (dev, plan's
posterior; recalibrated = open, supplementary; test = diamond); E real MedOff vs MedOn (Phase 8, null)."""
import numpy as np
import matplotlib.pyplot as plt

from .style import W2, CCOL, OI, PLABEL, letter

PHASES = (2, 3, 4, 7, 8)


def make(ctx):
    P = ctx.npz("results/phase4/posteriors/dev/posteriors_dev.npz")
    names = [str(n) for n in P["param_names"]]
    rec = ctx.csv("results/phase4/tables/recovery_dev_per_patient.csv")
    rsum = {r["parameter"]: r for r in ctx.csv("results/phase4/tables/recovery_dev.csv") if r["state"] == "OFF"}
    ident = {r["parameter"]: r for r in ctx.csv("results/phase4/tables/identifiability_H1.csv")}
    itest = {r["parameter"]: r for r in ctx.csv("results/phase7/tables/identifiability_test.csv")}
    cal = ctx.npz("results/phase3/metrics/calibration_arrays_ensemble.npz")
    hemi = ctx.csv("results/phase8/tables/off_on_per_hemisphere.csv")
    shift = {(r["analysis"], r["parameter"]): r for r in ctx.csv("results/phase8/tables/off_on_shift.csv")}

    order = sorted(names, key=lambda n: -float(ident[n]["median_shrinkage_OFF"]))
    fig = plt.figure(figsize=(W2, 8.6), layout="constrained")
    sA, sB, sCD, sE = fig.subfigures(4, 1, height_ratios=[1.55, 2.55, 2.05, 1.75])

    # A: example posteriors (violins in unit space) with the true value
    ax = sA.subplots()
    pid = str(P["patient_id"][0]); S = P["samples_unit_off"][0]
    truth = {r["parameter"]: float(r["truth_unit"]) for r in rec if r["patient_id"] == pid and r["state"] == "OFF"}
    pos = np.arange(len(order))
    vp = ax.violinplot([S[:, names.index(n)] for n in order], positions=pos, widths=0.8, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(OI["sky"]); b.set_edgecolor("none"); b.set_alpha(0.8)
    ax.scatter(pos, [truth[n] for n in order], marker="_", s=120, color=OI["vermillion"], lw=1.5, zorder=3, label="true value")
    ax.set_xticks(pos, [PLABEL[n] for n in order]); ax.set_ylim(0, 1); ax.set_ylabel("Posterior (unit space)")
    ax.legend(loc="upper right"); ax.set_title(f"Example posterior, development patient {pid} (OFF), 1,000 samples")
    letter(ax, "A", dx=-0.06)

    # B: recovery scatter per parameter
    axs = sB.subplots(2, 5, sharex=True, sharey=True)
    for ax, n in zip(axs.ravel(), order):
        rr = [r for r in rec if r["parameter"] == n and r["state"] == "OFF"]
        t = np.array([float(r["truth_unit"]) for r in rr]); m = np.array([float(r["post_mean_unit"]) for r in rr])
        sd = np.array([float(r["post_sd_unit"]) for r in rr])
        ax.errorbar(t, m, yerr=sd, fmt="o", ms=2.2, lw=0.4, color=OI["blue"], ecolor="#9ecae1", elinewidth=0.5)
        ax.plot([0, 1], [0, 1], color="#777777", lw=0.6, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(f"{PLABEL[n]}  ρ {float(rsum[n]['spearman_rho']):.2f}", fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("True (unit)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Posterior mean")
    letter(axs[0, 0], "B", dx=-0.35)

    # C: calibration; D: shrinkage
    axC, axD = sCD.subplots(1, 2, width_ratios=[1, 2.1])
    lv = cal["levels"]
    for k in range(cal["coverage"].shape[0]):
        axC.plot(lv, cal["coverage"][k], color="#bbbbbb", lw=0.6)
    axC.plot(lv, cal["joint"], color=OI["vermillion"], lw=1.4, label="joint")
    axC.plot([], [], color="#bbbbbb", lw=0.6, label="each parameter")
    axC.plot([0, 1], [0, 1], color="black", lw=0.6, ls="--")
    axC.set_xlim(0, 1); axC.set_ylim(0, 1); axC.set_aspect("equal")
    axC.set_xlabel("Nominal credible level"); axC.set_ylabel("Empirical coverage"); axC.legend(loc="upper left")
    axC.set_title("Calibration (ensemble NPE)"); letter(axC, "C", dx=-0.25)
    x = np.arange(len(order))
    sh = [float(ident[n]["median_shrinkage_OFF"]) for n in order]
    lo = [float(ident[n]["ci95_lo"]) for n in order]; hi = [float(ident[n]["ci95_hi"]) for n in order]
    col = [OI["blue"] if ident[n]["identifiable"] == "True" else "#9e9e9e" for n in order]
    axD.bar(x, sh, color=col, width=0.65)
    axD.errorbar(x, sh, yerr=[np.subtract(sh, lo), np.subtract(hi, sh)], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
    axD.scatter(x, [float(ident[n]["median_shrinkage_recal_supplementary"]) for n in order], facecolor="white",
                edgecolor="black", s=14, lw=0.7, zorder=3, label="recalibrated (supplementary)")
    axD.scatter(x, [float(itest[n]["mean_shrinkage_test"]) for n in order], marker="D", color=OI["vermillion"], s=12,
                zorder=4, label="test patients (Phase 7)")
    axD.axhline(0.5, color="black", lw=0.7, ls="--"); axD.text(len(order) - 0.5, 0.51, "threshold 0.5", ha="right", va="bottom", fontsize=6.5)
    axD.bar([0], [0], color=OI["blue"], label="identifiable (dev)"); axD.bar([0], [0], color="#9e9e9e", label="not identifiable")
    axD.set_xticks(x, [PLABEL[n] for n in order], rotation=0, fontsize=6.5); axD.set_ylim(0, 1.32); axD.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axD.set_ylabel("Posterior shrinkage"); axD.legend(loc="upper center", ncol=4, fontsize=6, handletextpad=0.3, columnspacing=0.8)
    axD.set_title("Identifiability (H1): median shrinkage, development patients (OFF), 95% CI"); letter(axD, "D", dx=-0.08)

    # E: real recordings, MedOff vs MedOn (Phase 8)
    axs = sE.subplots(1, 3)
    for ax, p in zip(axs, ["pd", "g_stn_gpe", "g_gpe_stn"]):
        for r in hemi:
            pr = r["projected_either_state"] == "True"
            ax.plot([0, 1], [float(r[f"{p}_off"]), float(r[f"{p}_on"])], color="#9e9e9e" if pr else OI["blue"],
                    ls="--" if pr else "-", lw=0.6, marker="o", ms=2.2, mfc="white" if pr else OI["blue"])
        s = shift[("primary: hemisphere", p)]
        ax.set_xticks([0, 1], ["MedOff", "MedOn"]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{PLABEL[p]}: Δ {float(s['median_diff_on_minus_off']):+.3f}, Holm p {float(s['p_holm']):.2g}", fontsize=7)
    axs[0].set_ylabel("Posterior mean (unit)")
    axs[0].plot([], [], color=OI["blue"], marker="o", ms=2.2, label="hemisphere")
    axs[0].plot([], [], color="#9e9e9e", ls="--", marker="o", ms=2.2, mfc="white", label="projected onto prior")
    axs[0].legend(loc="upper right", fontsize=6.5)
    sE.suptitle(f"Real STN-LFP (OpenNeuro ds004998), {len(hemi)} hemispheres: no medication shift", x=0.01, ha="left", fontsize=8)
    letter(axs[0], "E", dx=-0.28)
    return fig
