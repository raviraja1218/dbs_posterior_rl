"""Step 3.4: full NPE on the whole bank - hand-crafted features vs a 1D-CNN on the log spectrum; pick one on
held-out bank data only.

Definitions (CHANGE_LOG step 3.4, written before the run):
  split     valid bank items (Phase 2 decision), permutation numpy seed 61: the first 10,000 = HELD-OUT TEST
            (never used for training, early stopping or tuning; the first 1,000 of them are the step 3.5
            calibration items); the rest = training (sbi keeps 10% of it for early stopping)
  theta     prior-v2 unit cube (BoxUniform(0, 1)^10), as in step 3.3
  model A   NPE 'nsf' (sbi defaults: 5 transforms, 50 hidden, 10 bins) on the six features (z-scored by sbi)
  model B   NPE 'nsf' (same flow) with a jointly trained 1D-CNN embedding of the 100-bin log10 spectrum (1-100 Hz,
            device recording; z-scored per bin by sbi): Conv1d(1->16, k5) ReLU MaxPool2, Conv1d(16->32, k5) ReLU
            MaxPool2, Linear(800->64) ReLU, Linear(64->16)
  training  both: batch 512, lr 5e-4, early stopping after 20 epochs without validation improvement, at most 500
            epochs; torch seed 62 (A) and 63 (B); GPU
  choice    the model with the higher mean held-out log-probability of the true parameters (log q(theta|x), the
            flow density, on all 10,000 test items). The paired difference and its bootstrap 95% CI (2,000
            resamples, seed 64) are reported. The chosen model is saved as results/phase3/models/npe_final.pt
  reported  per-parameter Spearman rho between posterior mean (500 samples) and truth on the first 2,000 test
            items, for both models (descriptive; includes g_stn_gpe after the step 3.3 finding)
outputs   results/phase3/models/{npe_A_features.pt, npe_B_cnn.pt, npe_final.pt}, results/phase3/tables/npe_comparison.csv
          (Table S2), results/phase3/metrics/npe_full.json
"""
import csv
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
from dbsrl.inference import SpectrumCNN  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
N_TEST, N_REC, N_SAMP, MAXEP = (40, 20, 50, 5) if DEV else (10_000, 2_000, 500, 500)

from sbi.inference import NPE  # noqa: E402
from sbi.neural_nets import posterior_nn  # noqa: E402
from sbi.utils import BoxUniform  # noqa: E402


gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
valid = gb["valid"][:] & gf["ok"][:]
perm = np.random.default_rng(61).permutation(np.flatnonzero(valid))
te, tr = perm[:N_TEST], np.sort(perm[N_TEST:])
prior = Prior(); names = list(prior.names)
theta = prior.to_unit(gb["theta"][:].astype(float)).astype(np.float32)
X = {"A_features": gf["features"][:], "B_cnn": gf["log_spectrum"][:]}
dev = "cuda" if torch.cuda.is_available() else "cpu"
box = BoxUniform(torch.zeros(10, device=dev), torch.ones(10, device=dev), device=dev)
th_tr = torch.tensor(theta[tr], device=dev); th_te = torch.tensor(theta[te], device=dev)
res = {}
for (name, x), seed in zip(X.items(), (62, 63)):
    torch.manual_seed(seed)
    de = "nsf" if name == "A_features" else posterior_nn("nsf", embedding_net=SpectrumCNN())
    inf = NPE(prior=box, density_estimator=de, device=dev, show_progress_bars=False)
    t0 = time.time()
    est = inf.append_simulations(th_tr, torch.tensor(x[tr], device=dev)).train(
        training_batch_size=512, learning_rate=5e-4, stop_after_epochs=20, max_num_epochs=MAXEP)
    vl = np.array(inf.summary["validation_loss"]); ep = int(inf.summary["epochs_trained"][-1])
    est.eval()
    x_te = torch.tensor(x[te], device=dev)
    with torch.no_grad():
        lp = torch.cat([est.log_prob(th_te[i:i + 2000].unsqueeze(0), condition=x_te[i:i + 2000])[0]
                        for i in range(0, len(te), 2000)]).cpu().numpy()
    post = inf.build_posterior(est)
    torch.manual_seed(seed + 100)
    S = post.sample_batched((N_SAMP,), x=x_te[:N_REC], show_progress_bars=False).cpu().numpy()
    rho = {n: float(stats.spearmanr(S.mean(0)[:, j], theta[te[:N_REC], j]).statistic) for j, n in enumerate(names)}
    res[name] = {"epochs": ep, "converged": bool(ep < MAXEP and vl.min() < vl[0]), "best_val_loss": float(vl.min()),
                 "train_min": round((time.time() - t0) / 60, 1), "lp": lp, "rho": rho, "post": post, "est": est,
                 "n_weights": int(sum(p.numel() for p in est.parameters()))}
    torch.save({"posterior": post, "density_estimator": est, "train_idx": tr, "test_idx": te, "param_names": names,
                "input": "six features" if name == "A_features" else "log10 spectrum 1-100 Hz (100 bins)",
                "space": "Prior v2 unit cube"}, R / f"results/phase3/models/npe_{name}.pt")
    print(f"model {name}: {ep} epochs, {res[name]['train_min']} min, held-out mean log q {lp.mean():.3f}, "
          f"weights {res[name]['n_weights']}", flush=True)

dA, dB = res["A_features"]["lp"], res["B_cnn"]["lp"]
diff = dB - dA
rng = np.random.default_rng(64)
boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
ci = np.percentile(boot, [2.5, 97.5])
chosen = "B_cnn" if diff.mean() > 0 else "A_features"
reason = (f"higher mean held-out log-probability: B - A = {diff.mean():.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f}) "
          f"on {len(te)} held-out bank items")
c = res[chosen]
torch.save({"posterior": c["post"], "density_estimator": c["est"], "model": chosen, "train_idx": tr, "test_idx": te,
            "calibration_idx": te[:1000], "param_names": names, "space": "Prior v2 unit cube",
            "input": "six features" if chosen == "A_features" else "log10 spectrum 1-100 Hz (100 bins)",
            "reason": reason}, R / "results/phase3/models/npe_final.pt")
(R / "results/phase3/tables").mkdir(parents=True, exist_ok=True)
with open(R / "results/phase3/tables/npe_comparison.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "input", "trainable_weights", "epochs", "train_min", "held_out_mean_log_q", "held_out_sd_log_q",
                "chosen"] + [f"rho_{n}" for n in names])
    for name, r in res.items():
        w.writerow([name, "six features" if name == "A_features" else "log spectrum (CNN)", r["n_weights"], r["epochs"],
                    r["train_min"], f"{r['lp'].mean():.4f}", f"{r['lp'].std():.4f}", name == chosen] +
                   [f"{r['rho'][n]:.3f}" for n in names])
converged = all(r["converged"] for r in res.values())
pv.write_json(R / "results/phase3/metrics/npe_full.json", {
    "n_train": int(len(tr)), "n_test": int(len(te)), "split_seed": 61, "chosen": chosen, "reason": reason,
    "diff_B_minus_A": float(diff.mean()), "diff_ci95": ci.tolist(), "both_converged": converged,
    "models": {k: {kk: vv for kk, vv in v.items() if kk not in ("lp", "post", "est")} | {"mean_log_q": float(v["lp"].mean())}
               for k, v in res.items()},
    "PASS": bool(converged), "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=61, params={},
                                                                 require_clean=not DEV)})
print(f"{'parameter':11s} {'rho A':>7s} {'rho B':>7s}")
for n in names:
    print(f"{n:11s} {res['A_features']['rho'][n]:7.3f} {res['B_cnn']['rho'][n]:7.3f}")
print(f"chosen: {chosen} ({reason})")
print(f"both models converged: {converged}")
print("STEP 3.4 PASS" if converged else "STEP 3.4 FAIL")
