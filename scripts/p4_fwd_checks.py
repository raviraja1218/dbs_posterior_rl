"""Phase 4 forward checks (before the Phase 4 lock). Definitions written to CHANGE_LOG before the run.

Execution Plan: "Load the posterior summaries in the format the RL policy will receive: a vector of means and
log-standard-deviations of fixed length (needed in Phase 6)."
F1 RL input format: posterior_summaries.npz and .csv load; every vector has length 20 (10 unit-space means, then 10
   log-SDs, in the simulator's PARAM_NAMES order); all finite; CSV and NPZ identical; every patient has OFF and ON;
   50 dev + 150 test patients, disjoint, in the cohort order of cohort_features.npz.
F2 value ranges the policy can rely on: means in [0, 1]; posterior SD in (0, 0.5] (the largest SD a distribution on
   [0, 1] can have), i.e. log-SD <= log(0.5); a float32 batch tensor of shape (400, 20) builds without error.
F3 seal: sealed truth files hashed (never loaded), identical to results/phase2/logs/sealing.txt.
Output: results/phase4/metrics/forward_checks.json
"""
import csv
import pathlib
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.simulator.network import PARAM_NAMES  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
C = np.load(R / "data/p3_features/cohort_features.npz")
dev_ids = [str(i) for i in C["dev_ids"]]; test_ids = [str(i) for i in C["test_ids"]]
Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz")
V = Z["vectors"].astype(np.float64); keys = [str(k) for k in Z["key"]]; cols = [str(c) for c in Z["columns"]]
L = list(csv.DictReader((R / "results/phase4/tables/posterior_summaries.csv").read_text().splitlines()))
want = [f"mean_{n}" for n in PARAM_NAMES] + [f"logsd_{n}" for n in PARAM_NAMES]
Vc = np.array([[float(r[c]) for c in want] for r in L])
keys_csv = [f"{r['patient_id']}_{r['state']}" for r in L]
exp_keys = [f"{p}_{s}" for ids in (dev_ids, test_ids) for s in ("OFF", "ON") for p in ids]
f1 = {"length_20": V.shape[1] == 20 and cols == want, "finite": bool(np.isfinite(V).all()),
      "csv_equals_npz": keys_csv == keys and bool(np.allclose(Vc, V, atol=1e-5)),
      "keys_complete_in_cohort_order": keys == exp_keys,
      "n_dev": len(dev_ids), "n_test": len(test_ids), "disjoint": not set(dev_ids) & set(test_ids)}
f1["PASS"] = all(f1[k] for k in ("length_20", "finite", "csv_equals_npz", "keys_complete_in_cohort_order", "disjoint")) \
    and f1["n_dev"] == (2 if DEV else 50) and f1["n_test"] == (6 if DEV else 150)
m, ls = V[:, :10], V[:, 10:]
try:
    obs = torch.as_tensor(V, dtype=torch.float32); shape_ok = tuple(obs.shape) == (len(exp_keys), 20)
except Exception:   # noqa: BLE001
    shape_ok = False
f2 = {"means_in_unit": bool(((m >= 0) & (m <= 1)).all()), "logsd_max": float(ls.max()), "logsd_min": float(ls.min()),
      "logsd_le_log05": bool((ls <= np.log(0.5)).all()), "torch_batch_ok": shape_ok}
f2["PASS"] = f2["means_in_unit"] and f2["logsd_le_log05"] and shape_ok
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    mm = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if mm:
        ref[mm.group(2)] = mm.group(1)
f3 = {"files": len(ref), "seal_unchanged": bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items())}
f3["PASS"] = f3["seal_unchanged"]
PASS = f1["PASS"] and f2["PASS"] and f3["PASS"]
pv.write_json(R / "results/phase4/metrics/forward_checks.json",
              {"F1_rl_input_format": f1, "F2_value_ranges": f2, "F3_seal": f3, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={}, extra={"step": "4 forward"},
                                                  require_clean=not DEV)})
print(f"F1 RL input format (400 x 20, order, finite, csv = npz, complete): {'PASS' if f1['PASS'] else 'FAIL'}  {f1}")
print(f"F2 value ranges (means in [0,1], log-SD <= log 0.5, torch batch): {'PASS' if f2['PASS'] else 'FAIL'}  "
      f"log-SD range [{f2['logsd_min']:.2f}, {f2['logsd_max']:.2f}]")
print(f"F3 seal unchanged ({f3['files']} files): {'PASS' if f3['PASS'] else 'FAIL'}")
print("PHASE 4 FORWARD CHECKS PASS" if PASS else "PHASE 4 FORWARD CHECKS FAIL")
