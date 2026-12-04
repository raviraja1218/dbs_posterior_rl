"""Phase 3 forward checks (before the Phase 3 lock). Definitions written to CHANGE_LOG before the run.

F1 the frozen estimator (npe_final.pt) on 10 development patients' device recordings (OFF; the step 3.1/3.2
   60 s reduction): 1,000 posterior samples each without error; every sample finite and inside prior v2.
F2 band-power-only variant (Phase 7 ablation): an NPE on the two band-power features (bp_log_mean, bp_log_sd;
   step 3.1), trained on the step 3.4 training items with the same settings as step 3.4 model A (nsf, batch 512,
   lr 5e-4, stop after 20 epochs, torch seed 71); saved as results/phase3/models/npe_bp.pt. Check: it returns
   posteriors for the same 10 development patients (their 60 s band-power streams) without error and inside the
   prior. Its held-out log q and posterior-mean correlations are reported (descriptive, not a gate).
F3 a test patient's posterior from its recording only (recordings_test features), with the sealed truth files
   unopened: their SHA-256 must still match results/phase2/logs/sealing.txt.
Output: results/phase3/metrics/forward_checks.json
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
import dbsrl.inference  # noqa: E402,F401

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
dev = "cuda" if torch.cuda.is_available() else "cpu"
prior = Prior(); names = list(prior.names)
C = np.load(R / "data/p3_features/cohort_features.npz")
M = torch.load(R / "results/phase3/models/npe_final.pt", map_location=dev, weights_only=False)
post = M["posterior"]
key = "L" if "spectrum" in M["input"] else "F"


def check(samples):
    s = samples.cpu().numpy()
    phys = prior.from_unit(s.reshape(-1, 10))
    return bool(np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all() and prior.in_support(phys).all())


# ---------------- F1
torch.manual_seed(72)
x10 = torch.tensor(C[f"dev_{key}_off"][:10], dtype=torch.float32, device=dev)
try:
    S1 = post.sample_batched((1000,), x=x10, show_progress_bars=False); f1_ok = check(S1); f1_err = None
except Exception as e:      # noqa: BLE001
    f1_ok, f1_err = False, repr(e)
f1 = {"patients": [str(p) for p in C["dev_ids"][:10]], "samples_each": 1000, "estimator": M["model"],
      "all_inside_prior": f1_ok, "error": f1_err,
      "posterior_sd_unit_median": dict(zip(names, np.median(S1.cpu().numpy().std(0), 0).round(4).tolist())) if f1_ok else None,
      "PASS": f1_ok}
print(f"F1 frozen estimator on 10 dev patients: {'PASS' if f1_ok else 'FAIL'}" + (f" ({f1_err})" if f1_err else ""))

# ---------------- F2
from sbi.inference import NPE  # noqa: E402
from sbi.utils import BoxUniform  # noqa: E402
gb = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
gf = zarr.open_group(str(R / "data/p3_features/bank_features.zarr"), mode="r")
tr, te = np.asarray(M["train_idx"]), np.asarray(M["test_idx"])
th_u = prior.to_unit(gb["theta"][:].astype(float)).astype(np.float32)
BP = gf["bp_features"][:]
box = BoxUniform(torch.zeros(10, device=dev), torch.ones(10, device=dev), device=dev)
torch.manual_seed(71); t0 = time.time()
inf = NPE(prior=box, density_estimator="nsf", device=dev, show_progress_bars=False)
est = inf.append_simulations(torch.tensor(th_u[tr], device=dev), torch.tensor(BP[tr], device=dev)).train(
    training_batch_size=512, learning_rate=5e-4, stop_after_epochs=20, max_num_epochs=5 if DEV else 500)
ep = int(inf.summary["epochs_trained"][-1]); est.eval()
pbp = inf.build_posterior(est)
with torch.no_grad():
    lq = torch.cat([est.log_prob(torch.tensor(th_u[te[i:i + 2000]], device=dev).unsqueeze(0),
                                 condition=torch.tensor(BP[te[i:i + 2000]], device=dev))[0] for i in range(0, len(te), 2000)])
torch.manual_seed(73)
nr = min(2000, len(te))
Sr = pbp.sample_batched((200,), x=torch.tensor(BP[te[:nr]], device=dev), show_progress_bars=False).cpu().numpy().mean(0)
rho_bp = {n: float(stats.spearmanr(Sr[:, j], th_u[te[:nr], j]).statistic) for j, n in enumerate(names)}
torch.save({"posterior": pbp, "density_estimator": est, "train_idx": tr, "test_idx": te, "param_names": names,
            "input": "band-power features (bp_log_mean, bp_log_sd)", "space": "Prior v2 unit cube", "epochs": ep},
           R / "results/phase3/models/npe_bp.pt")
try:
    S2 = pbp.sample_batched((1000,), x=torch.tensor(C["dev_BP_off"][:10], dtype=torch.float32, device=dev), show_progress_bars=False)
    f2_ok = check(S2); f2_err = None
except Exception as e:      # noqa: BLE001
    f2_ok, f2_err = False, repr(e)
f2 = {"epochs": ep, "train_min": round((time.time() - t0) / 60, 1), "heldout_mean_log_q": float(lq.mean()),
      "posterior_mean_rho": rho_bp, "all_inside_prior": f2_ok, "error": f2_err, "PASS": f2_ok}
print(f"F2 band-power-only estimator: {ep} epochs, held-out mean log q {lq.mean().item():.3f}; on 10 dev patients "
      f"{'PASS' if f2_ok else 'FAIL'}" + (f" ({f2_err})" if f2_err else ""))
print("   posterior-mean rho (band power only): " + ", ".join(f"{n} {v:.2f}" for n, v in rho_bp.items()))

# ---------------- F3
seal = {l.split()[1]: l.split()[0] for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines()
        if len(l.split()) == 2 and len(l.split()[0]) == 64}
try:
    S3 = post.sample_batched((1000,), x=torch.tensor(C[f"test_{key}_off"][:1], dtype=torch.float32, device=dev), show_progress_bars=False)
    f3_post = check(S3); f3_err = None
except Exception as e:      # noqa: BLE001
    f3_post, f3_err = False, repr(e)
seal_ok = len(seal) == 2 and all(pv.sha256(R / k) == v for k, v in seal.items())
f3 = {"patient": str(C["test_ids"][0]), "posterior_ok": f3_post, "error": f3_err, "seal_unchanged": seal_ok,
      "PASS": bool(f3_post and seal_ok)}
print(f"F3 test patient {C['test_ids'][0]} posterior from recording only: {'ok' if f3_post else 'FAIL'}; "
      f"sealed truth checksums unchanged: {seal_ok}")
PASS = f1["PASS"] and f2["PASS"] and f3["PASS"]
pv.write_json(R / "results/phase3/metrics/forward_checks.json",
              {"F1_dev_patients": f1, "F2_band_power_variant": f2, "F3_test_patient_seal": f3, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=71, params={}, require_clean=not DEV)})
print("PHASE 3 FORWARD CHECKS PASS" if PASS else "PHASE 3 FORWARD CHECKS FAIL")
