"""Step 2.2 helper: amended-C4 population simulation, run as its own process by p2_2_pilot.py.

50 population draws (seed 35) on network seeds 20500-20549, OFF and ON stacked into one batch of 100,
5 s, noise on (key 35). Writes the LFP to the path in argv[1]. One init + one run per process: a second
simulation inside the pilot process segfaulted in jaxlib on the GPU (CHANGE_LOG step 2.2).
"""
import pathlib
import sys

import jax
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

T, POP_DRAW_SEED, POP_SEEDS = 5000, 35, np.arange(20500, 20550)
pop_off, pop_on = Prior().sample_population(len(POP_SEEDS), np.random.default_rng(POP_DRAW_SEED))
x = np.concatenate([pop_off, pop_on]).astype(np.float32)
seeds = np.concatenate([POP_SEEDS, POP_SEEDS])
net = nw.Network()
st, ij = net.init(ss.stack_instances(seeds), x)
_, _, lfp, _ = net.run(st, ij, x, T, jax.random.PRNGKey(POP_DRAW_SEED), noise=True)
lfp = np.asarray(lfp).astype(np.float32)
np.savez_compressed(sys.argv[1], lfp=lfp, theta=x, network_seeds=seeds, n_off=len(POP_SEEDS),
                    backend=jax.default_backend())
print(f"population runs ({jax.default_backend()}): {lfp.shape[0]} networks, "
      f"finite {int(np.isfinite(lfp).all(1).sum())}", flush=True)
