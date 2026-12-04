"""Step 3.1: feature pipeline unit tests (hand-made signals in tests/ only) + a smoke run on locked data.

Target (Execution Plan 3.1): all unit tests pass; features recover known peak frequency and exponent of
test signals within tolerance. Tolerances (tests/test_features.py, fixed before any real data is featurised):
  peak frequency +/- 1 Hz (4 s and 60 s); exponent unbiased within 0.05 over 20 random 4 s windows and within
  0.15 on each 60 s signal; burst rate within 10% and mean duration within 15% of the planted envelope; no
  NaN on peak-free signals; degenerate input raises.
The smoke run only checks that the pipeline executes on 20 bank items and 2 development patients (finite
output, run time); feature values are not inspected here (that is step 3.2).
Outputs: results/phase3/logs/unit_tests.txt, results/phase3/metrics/step3_1.json
"""
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.features import FEATURES, band_power_features, features, features_window, log_spectrum_window  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
(R / "results/phase3/logs").mkdir(parents=True, exist_ok=True)

r = subprocess.run([sys.executable, "-m", "pytest", "-v", "-W", "ignore", "tests/test_features.py", "tests/test_prior.py"],
                   cwd=R, capture_output=True, text=True)
(R / "results/phase3/logs/unit_tests.txt").write_text(r.stdout + r.stderr)
summary = [l for l in r.stdout.splitlines() if " passed" in l or " failed" in l or " error" in l]
print("unit tests:", summary[-1] if summary else r.stdout[-500:])
tests_ok = r.returncode == 0

dev_cfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
g = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
idx = np.arange(20)
t0 = time.time()
out = [features_window(rec.device_recording(x, dev_cfg, np.random.default_rng(int(s))), return_extra=True)
       for x, s in zip(g["lfp"][idx], g["device_seed"][idx])]
Fb = np.array([o[0] for o in out]); r2 = np.array([o[1]["r2"] for o in out])
Lb = np.array([log_spectrum_window(x) for x in g["lfp"][idx]])
_, bp = rec.band_power_stream(rec.device_recording(g["lfp"][0], dev_cfg, np.random.default_rng(int(g["device_seed"][0]))), dev_cfg)
t_item = (time.time() - t0) / len(idx)
dev = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
t1 = time.time()
Fp = np.array([features(x) for x in dev["rec_off"][:2]])
t_pat = (time.time() - t1) / 2
smoke_ok = bool(np.isfinite(Fb).all() and np.isfinite(Lb).all() and np.isfinite(Fp).all()
                and np.isfinite(band_power_features(bp)).all() and Lb.shape == (20, 100))
print(f"smoke run: 20 bank items {t_item * 1000:.0f} ms/item, 2 dev patients {t_pat:.2f} s/patient, finite {smoke_ok}")
print(f"estimated step 3.2 CPU time (single core): bank {t_item * 200_000 / 3600:.1f} h, cohort "
      f"{t_pat * 400 / 60:.1f} min")
print(f"FOOOF R2 on the 20 smoke items: min {r2.min():.3f}, median {np.median(r2):.3f}")
prereg = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines()
          if any(k in l for k in ("R²", "R^2", "R2", "r_squared", "r2"))]
print("PREREGISTRATION lines on FOOOF fit quality (used by step 3.2):")
for l in prereg:
    print("   ", l)
PASS = tests_ok and smoke_ok
pv.write_json(R / "results/phase3/metrics/step3_1.json",
              {"unit_tests_passed": tests_ok, "unit_test_summary": summary[-1] if summary else "",
               "smoke_finite": smoke_ok, "smoke_r2": r2.round(4).tolist(), "prereg_r2_lines": prereg, "s_per_bank_item": t_item, "s_per_patient": t_pat,
               "features": list(FEATURES),
               "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={},
                                                  require_clean=not DEV)})
print("STEP 3.1 PASS" if PASS else "STEP 3.1 FAIL")
