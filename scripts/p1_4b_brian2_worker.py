"""Step 1.4 helper: one Brian2 network (PD, no DBS) in its own process (Brian2 slows down when several
networks are built in one process). Called by p1_4_numerics.py: python p1_4b_brian2_worker.py SEED T_MS OUT.npz"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.simulator import brian2_model as bm  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

seed, T, out = int(sys.argv[1]), float(sys.argv[2]), pathlib.Path(sys.argv[3])
r = bm.simulate(ss.make_instance(seed), 1.0, T)
np.savez_compressed(out, counts=np.stack([r["counts"][p] for p in nw.POPS], -1), target=r["target"],
                    meta=json.dumps({"seed": seed, "T_ms": T, "pd": 1.0, "target": r["target"]}))
print(f"brian2 seed {seed} done ({r['target']})")
