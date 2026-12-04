"""Step 3.5 follow-up: (0) the official verdict under the PREREGISTERED 3.5 criteria, then, because the NPE is
overconfident, the Execution Plan's prescribed order: (1) check data first (NaN, outliers, duplicates, leakage);
(2) only then an ensemble of 5 estimators. "Do not add model complexity first."

PREREGISTRATION 3.5 (governs; it replaces the stricter definitions written for the first run):
  "SBC: 1,000 held-out items, 20 rank bins per parameter, <= 1 bin outside the 99% binomial band [D];
   coverage at nominal 50% and 90% >= nominal - 0.05 [D]"
  coverage is applied to every parameter's marginal central interval AND to the joint (HPD) expected coverage,
  as declared for the first run.
Part 0  re-judge the single model B from results/phase3/metrics/calibration_arrays.npz (no resampling).
Part 1  data checks on the step 3.4 split (training vs held-out, model B input = log spectrum):
        D1 NaN/inf; D2 items with any bin |robust z| > 8 (reported, never removed); D3 duplicate network seeds,
        theta rows or x rows; D4 overlap between training and held-out (indices, seeds, theta rows, x rows).
        A D1/D3/D4 problem stops here (fix data first).
Part 2  ensemble of 5 model-B NPEs (identical settings to step 3.4): member 1 = the step 3.4 model (seed 63),
        members 2-5 trained with torch seeds 66-69 (resumable: saved members are reused). Equal-weight mixture
        (src/dbsrl/inference/ensemble.py).
Part 3  calibration of the ensemble on the same 1,000 items: 1,000 samples per item (200 per member; torch
        seed 70), the same PREREGISTERED criteria. If it passes, the ensemble becomes npe_final.pt (the single
        model is kept as npe_final_single.pt) and its figures become Fig 3C.
Outputs: results/phase3/metrics/calibration_fix.json, results/phase3/models/ensemble/, figures *_ensemble.{pdf,png}
"""
import pathlib
import shutil
import sys
import time

import numpy as np
import torch
import zarr
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.inference import EnsemblePosterior, SpectrumCNN  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
MOD = R / "results/phase3/models"
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
MAXEP = 5 if DEV else 500
prior = Prior(); names = list(prior.names)


def verdict(ranks, L, cov, joint, n):
    """PREREGISTERED 3.5 criteria."""
    edges = np.linspace(0, L + 1, 21)
    lo, hi = stats.binom.ppf([0.005, 0.995], n, 1 / 20)
    out_bins = np.array([int(((h := np.histogram(ranks[:, j], bins=edges)[0]) < lo).sum() + (h > hi).sum())
                         for j in range(ranks.shape[1])])
    i50, i90 = list(LEVELS).index(0.5), list(LEVELS).index(0.9)
    marg_ok = (cov[:, i50] >= 0.45) & (cov[:, i90] >= 0.85)
    joint_ok = bool(joint[i50] >= 0.45 and joint[i90] >= 0.85)
    sbc_ok = bool((out_bins <= 1).all())
    return {"sbc_bins_outside_band": dict(zip(names, out_bins.tolist())), "band": [float(lo), float(hi)],
            "sbc_PASS": sbc_ok, "coverage50": dict(zip(names, cov[:, i50].round(4).tolist())),
            "coverage90": dict(zip(names, cov[:, i90].round(4).tolist())), "marginal_ok": dict(zip(names, marg_ok.tolist())),
            "joint50": float(joint[i50]), "joint90": float(joint[i90]), "joint_ok": joint_ok,
            "coverage_PASS": bool(marg_ok.all() and joint_ok), "PASS": bool(sbc_ok and marg_ok.all() and joint_ok)}


def show(tag, v):
    print(f"--- {tag}")
    print(f"{'parameter':11s} {'SBC bins out':>12s} {'cov50':>6s} {'cov90':>6s}")
    for n_ in names:
        print(f"{n_:11s} {v['sbc_bins_outside_band'][n_]:12d} {v['coverage50'][n_]:6.3f} {v['coverage90'][n_]:6.3f}")
    print(f"joint (HPD) {'':12s} {v['joint50']:6.3f} {v['joint90']:6.3f}")
    print(f"SBC (<= 1 bin outside 99% band): {'PASS' if v['sbc_PASS'] else 'FAIL'}; coverage at 50/90% >= nominal - 0.05: "
          f"{'PASS' if v['coverage_PASS'] else 'FAIL'}  ->  {'PASS' if v['PASS'] else 'FAIL'}")


# ---------------- Part 0
A = np.load(R / "results/phase3/metrics/calibration_arrays.npz")
v0 = verdict(A["ranks"], int(A["L"]), A["coverage"], A["joint"], len(A["idx"]))
show("Part 0: single model B under the PREREGISTERED criteria", v0)
out = {"part0_single_model_prereg": v0}

# ---------------- Part 1
dev = "cuda" if torch.cuda.is_available() else "cpu"
M = torch.load(MOD / "npe_final.pt", map_location=dev, weights_only=False)
tr, te, cal = np.asarray(M["train_idx"]), np.asarray(M["test_idx"]), np.asarray(M["calibration_idx"])
gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
X = gf["log_spectrum"][:]; TH = gb["theta"][:]; SD = gb["network_seed"][:]
both = np.concatenate([tr, te])
d1 = int((~np.isfinite(X[both])).sum() + (~np.isfinite(TH[both])).sum())
med = np.median(X[tr], 0); mad = stats.median_abs_deviation(X[tr], axis=0, scale="normal")
d2 = int((np.abs((X[both] - med) / np.where(mad > 0, mad, 1)) > 8).any(1).sum())
dup = lambda a: int(len(a) - len(np.unique(a, axis=0)))
d3 = {"network_seed": dup(SD[both]), "theta_rows": dup(TH[both]), "x_rows": dup(X[both])}
rows = lambda a: {r.tobytes() for r in a}
d4 = {"indices": int(len(np.intersect1d(tr, te))), "network_seeds": int(len(np.intersect1d(SD[tr], SD[te]))),
      "theta_rows": len(rows(TH[tr]) & rows(TH[te])), "x_rows": len(rows(X[tr]) & rows(X[te]))}
problem = d1 > 0 or sum(d3.values()) > 0 or sum(d4.values()) > 0
print(f"--- Part 1 data checks: D1 NaN {d1}; D2 items with an extreme bin {d2} (reported); D3 {d3}; D4 {d4}")
print("data checks:", "PROBLEM FOUND - fix data first, ensemble not run" if problem else "nothing to fix")
out["part1_data_checks"] = {"D1": d1, "D2_items_extreme_bin": d2, "D3": d3, "D4": d4, "problem": bool(problem)}

if not problem:
    # ---------------- Part 2
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    ens_dir = MOD / "ensemble"; ens_dir.mkdir(parents=True, exist_ok=True)
    first = ens_dir / "npe_B_cnn_seed63.pt"
    if not first.exists():
        shutil.copy(MOD / "npe_B_cnn.pt", first)
    box = BoxUniform(torch.zeros(10, device=dev), torch.ones(10, device=dev), device=dev)
    th_u = prior.to_unit(TH.astype(float)).astype(np.float32)
    th_tr = torch.tensor(th_u[tr], device=dev); x_tr = torch.tensor(X[tr], device=dev)
    members, ests, info = [], [], []
    for seed in (63, 66, 67, 68, 69):
        f = ens_dir / f"npe_B_cnn_seed{seed}.pt"
        if f.exists():
            d = torch.load(f, map_location=dev, weights_only=False)
            info.append({"seed": seed, "reused": True})
        else:
            torch.manual_seed(seed); t0 = time.time()
            inf = NPE(prior=box, density_estimator=posterior_nn("nsf", embedding_net=SpectrumCNN()), device=dev,
                      show_progress_bars=False)
            est = inf.append_simulations(th_tr, x_tr).train(training_batch_size=512, learning_rate=5e-4,
                                                            stop_after_epochs=20, max_num_epochs=MAXEP)
            vl = np.array(inf.summary["validation_loss"]); ep = int(inf.summary["epochs_trained"][-1])
            d = {"posterior": inf.build_posterior(est), "density_estimator": est, "train_idx": tr, "test_idx": te,
                 "param_names": names, "seed": seed, "epochs": ep}
            torch.save(d, f)
            info.append({"seed": seed, "epochs": ep, "converged": bool(ep < MAXEP and vl.min() < vl[0]),
                         "train_min": round((time.time() - t0) / 60, 1)})
            print(f"  member seed {seed}: {ep} epochs, {info[-1]['train_min']} min", flush=True)
        d["density_estimator"].eval()
        members.append(d["posterior"]); ests.append(d["density_estimator"])
    ens = EnsemblePosterior(members, ests)
    out["part2_members"] = info

    # ---------------- Part 3
    th_cal = th_u[cal]; x_cal = torch.tensor(X[cal], device=dev); n = len(cal); L = 1000
    torch.manual_seed(70)
    S = torch.cat([ens.sample_batched((L,), x=x_cal[i:i + 100]) for i in range(0, n, 100)], dim=1)
    Sn = S.cpu().numpy()
    ranks = (Sn < th_cal[None]).sum(0)
    cov = np.zeros((10, len(LEVELS)))
    for k, a in enumerate(LEVELS):
        lo_, hi_ = np.quantile(Sn, (1 - a) / 2, axis=0), np.quantile(Sn, (1 + a) / 2, axis=0)
        cov[:, k] = ((th_cal >= lo_) & (th_cal <= hi_)).mean(0)
    tt = torch.tensor(th_cal, device=dev)
    lq_true = torch.cat([ens.log_prob_batched(tt[i:i + 100].unsqueeze(0), x_cal[i:i + 100])[0] for i in range(0, n, 100)])
    lq_s = torch.cat([ens.log_prob_batched(S[:, i:i + 100], x_cal[i:i + 100]) for i in range(0, n, 100)], dim=1)
    alpha = (lq_s > lq_true[None]).float().mean(0).cpu().numpy()
    joint = np.array([(alpha <= a).mean() for a in LEVELS])
    v3 = verdict(ranks, L, cov, joint, n)
    show("Part 3: ensemble of 5 under the PREREGISTERED criteria", v3)
    xt = torch.tensor(X[te], device=dev); tht = torch.tensor(th_u[te], device=dev)
    lq_mix = torch.cat([ens.log_prob_batched(tht[i:i + 2000].unsqueeze(0), xt[i:i + 2000])[0] for i in range(0, len(te), 2000)])
    print(f"held-out mean log q: ensemble {lq_mix.mean().item():.3f} (single model B in step 3.4 for comparison)")
    np.savez_compressed(R / "results/phase3/metrics/calibration_arrays_ensemble.npz", ranks=ranks, coverage=cov,
                        joint=joint, alpha=alpha, levels=LEVELS, idx=cal, L=L)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
    edges = np.linspace(0, L + 1, 21); band = v3["band"]
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.2), sharex=True, sharey=True)
    for j, ax in enumerate(axes.ravel()):
        ax.axhspan(band[0], band[1], color="#dddddd", lw=0, zorder=0)
        ax.hist(ranks[:, j], bins=edges, color="#0072b2", alpha=0.85)
        ax.set_title(f"{names[j]}  bins out {v3['sbc_bins_outside_band'][names[j]]}"); ax.set_xticks([0, L // 2, L])
    for ax in axes[1]:
        ax.set_xlabel("Rank of true value")
    for ax in axes[:, 0]:
        ax.set_ylabel("Items")
    fig.suptitle(f"SBC ranks, NPE ensemble of 5, {n} held-out bank items; grey band = 99% binomial range",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(R / f"results/phase3/figures/sbc_ranks_ensemble.{ext}")
    plt.close(fig)
    margin = 0.05
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.0), sharex=True, sharey=True)
    for ax, (t, c) in zip(axes.ravel(), [(names[j], cov[j]) for j in range(10)] + [("joint (HPD)", joint)]):
        ax.fill_between(LEVELS, LEVELS - margin, LEVELS, color="#dddddd", lw=0)
        ax.plot([0, 1], [0, 1], color="#888888", lw=0.8)
        ax.plot(LEVELS, c, "o-", ms=2.5, lw=1, color="#d55e00" if t.startswith("joint") else "#0072b2")
        ax.set_title(t); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    axes.ravel()[-1].axis("off")
    axes[0, 5].tick_params(labelbottom=True); axes[0, 5].set_xlabel("Credible level")
    for ax in axes[1]:
        ax.set_xlabel("Credible level")
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical coverage")
    fig.suptitle("Expected coverage, NPE ensemble of 5 (grey: allowed 0.05 below the diagonal)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(R / f"results/phase3/figures/coverage_ensemble.{ext}")
    plt.close(fig)
    out.update({"part3_ensemble_prereg": v3, "ensemble_heldout_mean_log_q": float(lq_mix.mean())})
    if v3["PASS"]:
        if not (MOD / "npe_final_single.pt").exists():
            shutil.copy(MOD / "npe_final.pt", MOD / "npe_final_single.pt")
        for stem in ("sbc_ranks", "coverage"):
            for ext in ("pdf", "png"):
                src = R / f"results/phase3/figures/{stem}.{ext}"
                if src.exists():
                    shutil.copy(src, R / f"results/phase3/figures/{stem}_single.{ext}")
                shutil.copy(R / f"results/phase3/figures/{stem}_ensemble.{ext}", src)
        torch.save({"posterior": ens, "members": [str(ens_dir / f"npe_B_cnn_seed{s}.pt") for s in (63, 66, 67, 68, 69)],
                    "model": "B_cnn_ensemble5", "train_idx": tr, "test_idx": te, "calibration_idx": cal,
                    "param_names": names, "space": "Prior v2 unit cube", "input": "log10 spectrum 1-100 Hz (100 bins)",
                    "reason": M["reason"] + "; ensemble of 5 for calibration (step 3.5, plan remedy)"},
                   MOD / "npe_final.pt")
        print("npe_final.pt = ensemble of 5 (single model kept as npe_final_single.pt); Fig 3C = ensemble figures")
    out["PASS"] = v3["PASS"]
    print("STEP 3.5 PASS (ensemble)" if v3["PASS"] else "STEP 3.5 FAIL (ensemble)")
else:
    out["PASS"] = False
    print("STEP 3.5 FAIL (data problem)")
out["provenance"] = pv.provenance_record("configs/phase2_prior.yaml", seed=70, params={}, require_clean=not DEV)
pv.write_json(R / "results/phase3/metrics/calibration_fix.json", out)
