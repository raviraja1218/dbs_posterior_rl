"""Step 1.1 (part a): reference frequency-current curves from the literal NumPy port of the authors'
code (src/dbsrl/simulator/reference_np.py, float64). Run BEFORE p1_1_neurons.py and commit the
output; the JAX simulator is then compared against this fixed reference.

Output: configs/phase1_reference_fI.csv (+ .meta.json with provenance).
Protocol (CHANGE_LOG 2026-12-03, D1): isolated cells, constant extra current -2..20 uA/cm2 in
steps of 1, 2500 ms, spikes counted in the last 2000 ms, dt = 0.01 ms.
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.simulator import reference_np as rn  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output

LEVELS = np.arange(-2, 21, 1, dtype=float)
T_MS, WIN_START_MS, DT = 2500.0, 500.0, 0.01
CONDITIONS = [("th", "th", 0.0), ("stn", "stn", 0.0), ("gpe", "gpe", 0.0), ("gpi", "gpi", 0.0),
              ("str_healthy", "str_d2", 0.0), ("str_pd", "str_d2", 1.0),
              ("ctx_rs", "ctx_rs", 0.0), ("ctx_fsi", "ctx_fsi", 0.0)]

rows = []
for label, kind, pd in CONDITIONS:
    t0 = time.time()
    spikes, _ = rn.simulate_cell(kind, LEVELS, T_MS, DT, pd=pd)
    win_s = (T_MS - WIN_START_MS) / 1000.0
    for I, s in zip(LEVELS, spikes):
        n = int(np.sum(s * DT > WIN_START_MS))
        rows.append({"condition": label, "cell": kind, "pd": pd, "I_uA_cm2": I, "rate_hz": n / win_s})
    print(f"{label:12s} done in {time.time() - t0:5.1f} s")

out = pv.ROOT / "configs/phase1_reference_fI.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
meta = pv.provenance_record("configs/phase1_sim.yaml", seed=0,
                            params={"T_ms": T_MS, "window_start_ms": WIN_START_MS, "dt": DT},
                            extra={"generator": "reference_np (float64, literal port of ModelDB 206232)",
                                   "levels": LEVELS.tolist()},
                            require_clean=not DEV)
pv.write_json(out.with_suffix(".meta.json"), meta)
print("wrote", out)
