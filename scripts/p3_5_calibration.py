"""Step 3.5: calibration of the chosen NPE (npe_final.pt) on 1,000 held-out bank items.

Definitions (CHANGE_LOG step 3.5, written before the run; pre-registered target: "no systematic SBC bias;
coverage curves on or above the diagonal (not overconfident)"):
  items     the 1,000 calibration items fixed in step 3.4 (first 1,000 of the seed-61 held-out set); never used
            in training, early stopping or model choice
  samples   L = 999 posterior samples per item (torch seed 65), in the prior-v2 unit cube
  SBC       rank of the true value among the 999 samples, per parameter (0..999). Uniformity: chi-square test on
            20 equal bins (expected 50 per bin); Holm over the 10 parameters. PASS: no Holm-corrected p < 0.01
  coverage  (i) marginal central credible intervals at levels 0.10, 0.20, ... 0.90, 0.95, per parameter;
            (ii) joint expected coverage (Hermans et al. 2022): for each item the share of posterior samples
            with higher log q than the truth. PASS: at every level, empirical coverage >= nominal minus the 99%
            binomial margin, 2.576 * sqrt(a(1 - a) / 1000) (i.e. not overconfident beyond Monte Carlo error)
  stored    ranks, coverage tables and the joint alpha values (results/phase3/metrics/calibration.json and
            calibration_arrays.npz), so the verdict can be recomputed without resampling
outputs   results/phase3/figures/sbc_ranks.{pdf,png}, coverage.{pdf,png} (Fig 3C), results/phase3/metrics/calibration.json
"""
import json
import pathlib
import re
import sys
import time

import numpy as np
import torch
import zarr
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
import dbsrl.inference  # noqa: E402,F401  (SpectrumCNN must be importable to load model B)

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
L = 99 if DEV else 999
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*3\.5\s*\|", l.strip())]
print("PREREGISTRATION row 3.5:", row[0] if row else "(none found)")

dev = "cuda" if torch.cuda.is_available() else "cpu"
M = torch.load(R / "results/phase3/models/npe_final.pt", map_location=dev, weights_only=False)
post, est, idx = M["posterior"], M["density_estimator"], np.asarray(M["calibration_idx"])
est.eval()
gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
prior = Prior(); names = list(prior.names)
theta = prior.to_unit(gb["theta"].get_orthogonal_selection((idx, slice(None))).astype(float)).astype(np.float32)
key = "features" if M["model"] == "A_features" else "log_spectrum"
x = torch.tensor(gf[key].get_orthogonal_selection((idx, slice(None))), device=dev)
n = len(idx)
t0 = time.time()
torch.manual_seed(65)
S = torch.cat([post.sample_batched((L,), x=x[i:i + 100], show_progress_bars=False) for i in range(0, n, 100)], dim=1)
Sn = S.cpu().numpy()                                     # (L, n, 10)
ranks = (Sn < theta[None]).sum(0)                        # (n, 10), 0..L
# SBC chi-square, 20 bins
nb = 20
edges = np.linspace(0, L + 1, nb + 1)
chi = []
for j in range(10):
    h, _ = np.histogram(ranks[:, j], bins=edges)
    chi.append(stats.chisquare(h))
pvals = np.array([c.pvalue for c in chi])
order = np.argsort(pvals); holm = np.empty(10); run = 0.0
for r_, i in enumerate(order):
    run = max(run, min(1.0, (10 - r_) * pvals[i])); holm[i] = run
sbc_ok = bool((holm >= 0.01).all())
# marginal central-interval coverage
cov = np.zeros((10, len(LEVELS)))
for k, a in enumerate(LEVELS):
    lo, hi = np.quantile(Sn, (1 - a) / 2, axis=0), np.quantile(Sn, (1 + a) / 2, axis=0)   # (n, 10)
    cov[:, k] = ((theta >= lo) & (theta <= hi)).mean(0)
# joint expected coverage (HPD rank by log q)
with torch.no_grad():
    lq_true = torch.cat([est.log_prob(torch.tensor(theta[i:i + 100], device=dev).unsqueeze(0), condition=x[i:i + 100])[0]
                         for i in range(0, n, 100)])
    lq_s = torch.cat([est.log_prob(S[:, i:i + 100], condition=x[i:i + 100]) for i in range(0, n, 100)], dim=1)
alpha = (lq_s > lq_true[None]).float().mean(0).cpu().numpy()          # share of samples "more probable" than truth
joint = np.array([(alpha <= a).mean() for a in LEVELS])
margin = 2.576 * np.sqrt(LEVELS * (1 - LEVELS) / n)
cov_ok_marg = (cov >= LEVELS - margin).all(1)
cov_ok_joint = bool((joint >= LEVELS - margin).all())
cov_ok = bool(cov_ok_marg.all() and cov_ok_joint)
PASS = sbc_ok and cov_ok

np.savez_compressed(R / "results/phase3/metrics/calibration_arrays.npz", ranks=ranks, coverage=cov, joint=joint,
                    alpha=alpha, levels=LEVELS, idx=idx, L=L)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
band = stats.binom.ppf([0.005, 0.995], n, 1 / nb)
fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.2), sharex=True, sharey=True)
for j, ax in enumerate(axes.ravel()):
    ax.axhspan(band[0], band[1], color="#dddddd", lw=0, zorder=0)
    ax.hist(ranks[:, j], bins=edges, color="#0072b2", alpha=0.85)
    ax.set_title(f"{names[j]}  p(Holm) {holm[j]:.2f}")
    ax.set_xticks([0, L // 2, L])
for ax in axes[1]:
    ax.set_xlabel("Rank of true value")
for ax in axes[:, 0]:
    ax.set_ylabel("Items")
fig.suptitle(f"SBC ranks, {n} held-out bank items ({L} samples each); grey band = 99% range under uniformity",
             x=0.01, ha="left", fontsize=9)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase3/figures/sbc_ranks.{ext}")
plt.close(fig)
fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.0), sharex=True, sharey=True)
panels = [(names[j], cov[j]) for j in range(10)] + [("joint (HPD)", joint)]
for ax, (t, c) in zip(axes.ravel(), panels):
    ax.fill_between(LEVELS, LEVELS - margin, LEVELS + margin, color="#dddddd", lw=0)
    ax.plot([0, 1], [0, 1], color="#888888", lw=0.8)
    ax.plot(LEVELS, c, "o-", ms=2.5, lw=1, color="#d55e00" if t.startswith("joint") else "#0072b2")
    ax.set_title(t); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
axes.ravel()[-1].axis("off")
axes[0, 5].tick_params(labelbottom=True); axes[0, 5].set_xlabel("Credible level")
for ax in axes[1]:
    ax.set_xlabel("Credible level")
for ax in axes[:, 0]:
    ax.set_ylabel("Empirical coverage")
fig.suptitle("Expected coverage on held-out bank items (below the diagonal = overconfident)", x=0.01, ha="left", fontsize=9)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase3/figures/coverage.{ext}")
plt.close(fig)

pv.write_json(R / "results/phase3/metrics/calibration.json", {
    "model": M["model"], "n_items": int(n), "samples_per_item": L, "prereg_row": row[0] if row else None,
    "sbc": {"chi2_p": dict(zip(names, pvals.round(5).tolist())), "holm_p": dict(zip(names, holm.round(5).tolist())),
            "PASS": sbc_ok},
    "coverage": {"levels": LEVELS.tolist(), "margin99": margin.round(4).tolist(),
                 "marginal": {nm: cov[j].round(4).tolist() for j, nm in enumerate(names)},
                 "marginal_ok": dict(zip(names, cov_ok_marg.tolist())), "joint": joint.round(4).tolist(),
                 "joint_ok": cov_ok_joint, "PASS": cov_ok},
    "PASS": PASS, "wall_min": round((time.time() - t0) / 60, 1),
    "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=65, params={}, require_clean=not DEV)})
print(f"model {M['model']}, {n} items x {L} samples, {(time.time() - t0) / 60:.1f} min")
print(f"{'parameter':11s} {'SBC p(Holm)':>11s}  coverage at 0.5 / 0.9 / 0.95   marginal ok")
for j, nm in enumerate(names):
    print(f"{nm:11s} {holm[j]:11.3f}  {cov[j, 4]:.3f} / {cov[j, 8]:.3f} / {cov[j, 9]:.3f}          {cov_ok_marg[j]}")
print(f"joint (HPD) coverage at 0.5 / 0.9 / 0.95: {joint[4]:.3f} / {joint[8]:.3f} / {joint[9]:.3f}   ok {cov_ok_joint}")
print(f"SBC no systematic bias: {'PASS' if sbc_ok else 'FAIL'};  coverage not overconfident: {'PASS' if cov_ok else 'FAIL'}")
print("STEP 3.5 PASS" if PASS else "STEP 3.5 FAIL")
