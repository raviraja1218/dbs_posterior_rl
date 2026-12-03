"""Step 1.2 (part a): reference firing rates from the float64 transcription of the authors' network
(CHANGE_LOG D5): 10 network seeds x 10 s per state, first 1 s discarded.
Outputs: configs/phase1_reference_rates.json (means, SDs, ranges = mean +/- 50%) with provenance,
         data/p1_validation_runs/p1_2_ref_{healthy,pd}.npz (+ .json provenance).
Commit the outputs before running p1_2_network.py.
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.simulator import reference_network_np as rnet  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
SEEDS = list(range(100, 110))
T_MS, BURN_MS = (2000, 500) if "--quick" in sys.argv else (10000, 1000)  # --quick: dev dry run only
DATA = pv.ROOT / "data/p1_validation_runs"; DATA.mkdir(parents=True, exist_ok=True)
POPS = ("th", "stn", "gpe", "gpi", "d2", "d1", "rs", "fsi")

inst = ss.stack_instances(SEEDS)
summary = {"seeds": SEEDS, "T_ms": T_MS, "burn_ms": BURN_MS, "states": {}}
for state, pd in (("healthy", 0.0), ("pd", 1.0)):
    t0 = time.time()
    counts, lfp, _ = rnet.simulate(inst, pd, T_MS)
    rates = {p: counts[p][:, BURN_MS:].sum(1) / 10 / ((T_MS - BURN_MS) / 1000) for p in POPS}
    summary["states"][state] = {p: {"mean": float(r.mean()), "sd": float(r.std(ddof=1)),
                                    "range_lo": float(0.5 * r.mean()), "range_hi": float(1.5 * r.mean()),
                                    "per_seed": r.round(3).tolist()} for p, r in rates.items()}
    meta = pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS[0], params={"pd": pd},
                                extra={"generator": "reference_network_np float64", "seeds": SEEDS,
                                       "T_ms": T_MS}, require_clean=not DEV)
    f = DATA / f"p1_2_ref_{state}.npz"
    np.savez_compressed(f, counts=np.stack([counts[p] for p in POPS], -1), lfp=lfp, seeds=SEEDS,
                        pops=np.array(POPS), meta=json.dumps(meta))
    pv.write_json(f.with_suffix(".json"), meta)
    print(f"{state:8s} {time.time() - t0:6.0f} s  " +
          "  ".join(f"{p} {summary['states'][state][p]['mean']:.1f}" for p in POPS))

summary["provenance"] = pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS[0], params={},
                                             require_clean=not DEV)
pv.write_json(pv.ROOT / "configs/phase1_reference_rates.json", summary)
print("wrote configs/phase1_reference_rates.json")
