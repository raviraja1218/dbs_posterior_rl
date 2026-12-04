"""One simulation job in its own process (standing rule from step 2.2: one GPU simulation per process).

usage: python scripts/sim_worker.py JOB.npz OUT.npz
JOB.npz holds theta (B, 10), network_seeds (B,), T_ms, burn_ms, key_seed.
OUT.npz receives lfp (B, T_ms - burn_ms) float32, rates (B, 8) spikes/s per cell after the burn,
V_ok (B,) [all |V| < 200 mV and finite at the end], lfp_finite (B,), backend, and keys (B, 2) uint32:
the per-network noise keys Network.run derives from key_seed (jax.random.split(PRNGKey(key_seed), B)).
"""
import pathlib
import sys

import jax
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

job = np.load(sys.argv[1])
theta = job["theta"].astype(np.float32)
seeds, T, BURN, KEY = job["network_seeds"], int(job["T_ms"]), int(job["burn_ms"]), int(job["key_seed"])
net = nw.Network()
st, ij = net.init(ss.stack_instances(seeds), theta)
st, counts, lfp, _ = net.run(st, ij, theta, T, jax.random.PRNGKey(KEY), noise=True)
counts = np.asarray(counts)[:, BURN:]
lfp = np.asarray(lfp)[:, BURN:].astype(np.float32)
rates = counts.sum(1) / 10 / ((T - BURN) / 1000.0)
V_ok = np.all([np.isfinite(np.asarray(st[p]["V"])).all(1) & (np.abs(np.asarray(st[p]["V"])) < 200).all(1)
               for p in nw.POPS], axis=0)
keys = np.asarray(jax.random.split(jax.random.PRNGKey(KEY), len(seeds))).astype(np.uint32)
np.savez(sys.argv[2], lfp=lfp, rates=rates, V_ok=V_ok, lfp_finite=np.isfinite(lfp).all(1),
         backend=jax.default_backend(), keys=keys)
print(f"  worker ({jax.default_backend()}): {len(seeds)} networks x {T / 1000:g} s, "
      f"finite {int((V_ok & np.isfinite(lfp).all(1)).sum())}", flush=True)
