"""Step 3.3 FAIL follow-up, in the order the Execution Plan prescribes for an NPE failure:
"check data first: feature NaNs, extreme outliers, duplicated simulations, train/test leakage. Only then try an
ensemble of 5 estimators or fewer parameters. Do not add model complexity first."

Part 1 (data checks on the step 3.3 pilot sets, same seed-52 split):
  D1 NaN/inf in features or theta; D2 extreme outliers: |robust z| > 8 (median/MAD) per feature, counted and
  reported (genuine simulator outputs are never removed silently, so D2 alone does not stop Part 2);
  D3 duplicated simulations: identical network seeds, identical theta rows or identical feature rows;
  D4 train/test leakage: shared item indices, network seeds, theta rows or feature rows between the sets.
Part 2 (only if Part 1 finds nothing to fix): an ensemble of 5 NPEs, each exactly as in step 3.3 (sbi 'nsf'
  defaults, batch 256, lr 5e-4, stop after 20 epochs), torch seeds 55-59, same 10,000 training items. The
  ensemble posterior is the equal-weight mixture (100 samples from each member = 500). Judged by the SAME
  step 3.3 targets: every member converges; posterior means of g_stn_gpe and g_gpe_stn correlate with truth
  (Spearman rho > 0, one-sided p < 0.001) on the same 2,000 held-out items.
If Part 1 finds a problem, Part 2 does not run: the data problem is fixed first (CHANGE_LOG) and 3.3 re-run.
Outputs: results/phase3/metrics/npe_pilot_fix.json, results/phase3/models/npe_pilot_ensemble.pt,
         results/phase3/figures/pilot_recovery_ensemble.{pdf,png}
"""
import pathlib
import sys
import time

import numpy as np
import torch
import zarr
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
N_TRAIN, N_TEST, N_SAMP, K = (100, 40, 100, 5) if DEV else (10_000, 2_000, 500, 5)
LOOP = ("g_stn_gpe", "g_gpe_stn")

gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
valid = gb["valid"][:] & gf["ok"][:]
perm = np.random.default_rng(52).permutation(np.flatnonzero(valid))
tr, te = np.sort(perm[:N_TRAIN]), np.sort(perm[N_TRAIN:N_TRAIN + N_TEST])
prior = Prior(); names = list(prior.names)
theta, F, seeds = gb["theta"][:], gf["features"][:], gb["network_seed"][:]

# ---------------- Part 1: data checks
both = np.concatenate([tr, te])
d1 = int((~np.isfinite(F[both])).sum() + (~np.isfinite(theta[both])).sum())
med = np.median(F[tr], 0); mad = stats.median_abs_deviation(F[tr], axis=0, scale="normal")
z = np.abs((F[both] - med) / np.where(mad > 0, mad, 1))
d2 = {f: int((z[:, i] > 8).sum()) for i, f in enumerate(gf.attrs["features"])}
dup = lambda a: int(len(a) - len(np.unique(a, axis=0)))
d3 = {"network_seed": dup(seeds[both]), "theta_rows": dup(theta[both]), "feature_rows": dup(F[both])}
rows = lambda a: {r.tobytes() for r in a}
d4 = {"indices": int(len(np.intersect1d(tr, te))), "network_seeds": int(len(np.intersect1d(seeds[tr], seeds[te]))),
      "theta_rows": len(rows(theta[tr]) & rows(theta[te])), "feature_rows": len(rows(F[tr]) & rows(F[te]))}
problem = d1 > 0 or sum(d3.values()) > 0 or sum(d4.values()) > 0   # D2 is reported: outliers are genuine simulator
# outputs and are never removed silently (Phase 2 rule); they count as a problem only together with D1/D3/D4
print(f"D1 NaN/inf: {d1}")
print(f"D2 extreme outliers (|robust z| > 8) per feature: {d2}")
print(f"D3 duplicated simulations: {d3}")
print(f"D4 train/test leakage: {d4}")
print("data checks:", "PROBLEM FOUND - fix data first, ensemble not run" if problem else "nothing to fix")
out = {"D1_nan": d1, "D2_outliers": d2, "D3_duplicates": d3, "D4_leakage": d4, "data_problem": bool(problem)}

if not problem:
    from sbi.inference import NPE
    from sbi.utils import BoxUniform
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    th_tr = torch.tensor(prior.to_unit(theta[tr].astype(float)), dtype=torch.float32).to(dev)
    x_tr = torch.tensor(F[tr], dtype=torch.float32).to(dev); x_te = torch.tensor(F[te], dtype=torch.float32).to(dev)
    th_te = prior.to_unit(theta[te].astype(float))
    box = BoxUniform(torch.zeros(10, device=dev), torch.ones(10, device=dev), device=dev)
    members, conv, t0 = [], [], time.time()
    for k, seed in enumerate(range(55, 55 + K)):
        torch.manual_seed(seed)
        inf = NPE(prior=box, density_estimator="nsf", device=dev, show_progress_bars=False)
        est = inf.append_simulations(th_tr, x_tr).train(training_batch_size=256, learning_rate=5e-4,
                                                        stop_after_epochs=20, max_num_epochs=2000)
        vl = np.array(inf.summary["validation_loss"]); ep = int(inf.summary["epochs_trained"][-1])
        conv.append(bool(ep < 2000 and vl.min() < vl[0]))
        members.append(inf.build_posterior(est))
        print(f"  member {k + 1}/{K} (seed {seed}): {ep} epochs, best validation loss {vl.min():.3f}", flush=True)
    torch.manual_seed(60)
    S = np.concatenate([m.sample_batched((N_SAMP // K,), x=x_te, show_progress_bars=False).cpu().numpy()
                        for m in members], axis=0)
    mean = S.mean(0)
    rho = [stats.spearmanr(mean[:, j], th_te[:, j]) for j in range(10)]
    loop_ok = all(rho[names.index(p)].statistic > 0 and rho[names.index(p)].pvalue / 2 < 1e-3 for p in LOOP)
    PASS = all(conv) and loop_ok
    (R / "results/phase3/models").mkdir(parents=True, exist_ok=True)
    torch.save({"members": members, "train_idx": tr, "test_idx": te, "param_names": names,
                "features": list(gf.attrs["features"]), "space": "Prior v2 unit cube", "mixture": "equal weights"},
               R / "results/phase3/models/npe_pilot_ensemble.pt")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.4), sharex=True, sharey=True)
    for j, ax in enumerate(axes.ravel()):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, zorder=0)
        ax.scatter(th_te[:, j], mean[:, j], s=2, alpha=0.3, color="#0072b2" if names[j] in LOOP else "#555555", lw=0)
        ax.set_title(f"{names[j]}  rho {rho[j].statistic:.2f}")
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    for ax in axes[1]:
        ax.set_xlabel("True value (prior unit scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Posterior mean")
    fig.suptitle(f"Pilot NPE ensemble of {K}: held-out recovery ({len(te)} bank items; loop gains in blue)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(R / f"results/phase3/figures/pilot_recovery_ensemble.{ext}")
    plt.close(fig)
    out.update({"ensemble_size": K, "seeds": list(range(55, 55 + K)), "members_converged": conv,
                "spearman_posterior_mean_vs_truth": {n: {"rho": float(r.statistic), "p_two_sided": float(r.pvalue)}
                                                     for n, r in zip(names, rho)},
                "loop_gain_target_PASS": loop_ok, "PASS": PASS, "wall_min": round((time.time() - t0) / 60, 1)})
    for n, r in zip(names, rho):
        print(f"   {n:11s} rho {r.statistic:6.3f}  one-sided p {r.pvalue / 2:.1e}{'   <- loop gain' if n in LOOP else ''}")
    print(f"all members converged: {all(conv)}; loop gains correlate with truth: {'PASS' if loop_ok else 'FAIL'}")
    print("STEP 3.3 PASS (ensemble)" if PASS else "STEP 3.3 FAIL (ensemble)")
else:
    out["PASS"] = False
    print("STEP 3.3 FAIL (data problem)")
out["provenance"] = pv.provenance_record("configs/phase2_prior.yaml", seed=52, params={}, require_clean=not DEV)
pv.write_json(R / "results/phase3/metrics/npe_pilot_fix.json", out)
