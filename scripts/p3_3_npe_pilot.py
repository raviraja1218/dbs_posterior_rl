"""Step 3.3: pilot NPE (neural spline flow, sbi 0.27) on 10,000 bank items; test on held-out bank items.

Definitions (CHANGE_LOG step 3.3, written before the run):
  data      valid bank items only (Phase 2 decision). Random permutation of valid items (numpy seed 52):
            first 10,000 = pilot training set (sbi keeps 10% of it for early stopping), next 2,000 = held out
  theta     the 10 parameters mapped to the unit cube of prior v2 (Prior.to_unit; log scale for gains), where
            prior v2 is uniform: sbi prior = BoxUniform(0, 1)^10
  x         the six step 3.1/3.2 features (bank_features.zarr), z-scored by sbi
  model     NPE, density_estimator 'nsf' (sbi defaults: 5 transforms, 50 hidden units, 10 bins); batch 256,
            lr 5e-4, early stopping after 20 epochs without validation improvement; torch seed 53; GPU if present
  targets   (a) training converges: stopped by early stopping (not by an epoch cap) and the best validation loss
            lies below the first epoch's; (b) posterior means (500 samples per held-out item) correlate with
            the true values for the loop-gain parameters g_stn_gpe and g_gpe_stn. If the PREREGISTRATION row for 3.3
            states a minimum correlation, that number is used; otherwise "correlate" is read literally: Spearman
            rho > 0 with p < 0.001 (one-sided) for both. The other eight parameters are reported, not judged
outputs   results/phase3/models/npe_pilot.pt, results/phase3/figures/pilot_recovery.pdf (not in the paper),
          results/phase3/metrics/npe_pilot.json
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
N_TRAIN, N_TEST, N_SAMP = (100, 40, 100) if DEV else (10_000, 2_000, 500)
LOOP = ("g_stn_gpe", "g_gpe_stn")
import re  # noqa: E402
_row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*3\.3\s*\|", l.strip())]
_nums = [float(x) for l in _row for x in re.findall(r"(?<![\d.])0\.\d+", l)]
RHO_MIN = max(_nums) if _nums else 0.0
print("PREREGISTRATION row 3.3:", _row[0] if _row else "(none found)")
print(f"loop-gain criterion: Spearman rho {'>= ' + str(RHO_MIN) if _nums else '> 0'} with one-sided p < 0.001")

from sbi.inference import NPE  # noqa: E402
from sbi.utils import BoxUniform  # noqa: E402

gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
valid = gb["valid"][:] & gf["ok"][:]
perm = np.random.default_rng(52).permutation(np.flatnonzero(valid))
tr, te = np.sort(perm[:N_TRAIN]), np.sort(perm[N_TRAIN:N_TRAIN + N_TEST])
prior = Prior(); names = list(prior.names)
theta_all, F_all = gb["theta"][:], gf["features"][:]
th_tr = torch.tensor(prior.to_unit(theta_all[tr].astype(float)), dtype=torch.float32)
th_te = prior.to_unit(theta_all[te].astype(float))
x_tr = torch.tensor(F_all[tr], dtype=torch.float32); x_te = torch.tensor(F_all[te], dtype=torch.float32)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(53)
box = BoxUniform(torch.zeros(10, device=dev), torch.ones(10, device=dev), device=dev)
inf = NPE(prior=box, density_estimator="nsf", device=dev, show_progress_bars=False)
t0 = time.time()
est = inf.append_simulations(th_tr.to(dev), x_tr.to(dev)).train(training_batch_size=256, learning_rate=5e-4,
                                                                stop_after_epochs=20, max_num_epochs=2000)
summ = inf.summary
vl = np.array(summ["validation_loss"]); epochs = int(summ["epochs_trained"][-1])
converged = bool(epochs < 2000 and vl.min() < vl[0])
posterior = inf.build_posterior(est)
torch.manual_seed(54)
S = posterior.sample_batched((N_SAMP,), x=x_te.to(dev), show_progress_bars=False).cpu().numpy()   # (samp, items, 10)
mean = S.mean(0)
rho = [stats.spearmanr(mean[:, j], th_te[:, j]) for j in range(10)]
loop_ok = all((rho[names.index(p)].statistic >= RHO_MIN if _nums else rho[names.index(p)].statistic > 0)
              and rho[names.index(p)].pvalue / 2 < 1e-3 for p in LOOP)
PASS = converged and loop_ok
(R / "results/phase3/models").mkdir(parents=True, exist_ok=True)
torch.save({"posterior": posterior, "density_estimator": est, "train_idx": tr, "test_idx": te,
            "param_names": names, "features": list(gf.attrs["features"]), "space": "Prior v2 unit cube"},
           R / "results/phase3/models/npe_pilot.pt")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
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
fig.suptitle(f"Pilot NPE: held-out recovery ({len(te)} bank items, {N_TRAIN // 1000 if N_TRAIN >= 1000 else N_TRAIN}"
             f"{'k' if N_TRAIN >= 1000 else ''} training items; loop gains in blue)", x=0.01, ha="left", fontsize=9)
fig.tight_layout()
(R / "results/phase3/figures").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase3/figures/pilot_recovery.{ext}")
plt.close(fig)

pv.write_json(R / "results/phase3/metrics/npe_pilot.json", {
    "n_train": int(len(tr)), "n_test": int(len(te)), "device": dev, "epochs": epochs,
    "best_validation_loss": float(vl.min()), "first_validation_loss": float(vl[0]),
    "converged": converged, "wall_min": round((time.time() - t0) / 60, 2),
    "spearman_posterior_mean_vs_truth": {n: {"rho": float(r.statistic), "p": float(r.pvalue)} for n, r in zip(names, rho)},
    "loop_gain_target": {"params": list(LOOP), "rho_min": RHO_MIN, "PASS": loop_ok}, "PASS": PASS,
    "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=52, params={}, require_clean=not DEV)})
print(f"training: {epochs} epochs on {dev}, {(time.time() - t0) / 60:.1f} min; validation loss {vl[0]:.3f} -> "
      f"{vl.min():.3f}; converged {converged}")
for n, r in zip(names, rho):
    print(f"   {n:11s} rho {r.statistic:6.3f}{'   <- loop gain' if n in LOOP else ''}")
print(f"loop gains correlate with truth: {'PASS' if loop_ok else 'FAIL'}")
print("STEP 3.3 PASS" if PASS else "STEP 3.3 FAIL")
