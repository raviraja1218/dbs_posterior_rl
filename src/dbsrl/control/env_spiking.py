"""Simulator backend: the locked spiking network (src/dbsrl/simulator/network.py, simulator 1.1.0).

Each environment is one network instance: reset draws new instances from the given network seeds (instance arrays
change, shapes do not, so the chunk function compiles once per batch size). A chunk is Network.run(..., n_ms=100,
noise=True) with the state carried over; the DBS amplitude can change per chunk (Phase 1 forward check F2).
ok = LFP finite and every membrane potential finite with |V| < 200 mV (the blow-up rule used since Phase 1)."""
from __future__ import annotations

import jax
import numpy as np

from ..simulator import network as nw
from ..simulator import structure as ss


class SpikingBackend:
    def __init__(self, cfg_path=None):
        self.net = nw.Network(cfg_path); self.dt = self.net.dt
        self.seeds = None

    @staticmethod
    def key(seed: int, k: int):
        return jax.random.fold_in(jax.random.PRNGKey(seed), k)

    def set_network_seeds(self, seeds):
        self.seeds = np.asarray(seeds, np.int64)

    def init(self, params):
        assert self.seeds is not None and len(self.seeds) == len(params), "call set_network_seeds before reset"
        st, self.inst = self.net.init(ss.stack_instances(self.seeds), np.asarray(params, np.float32))
        return st

    def run(self, state, params, amp_uA, key, n_ms):
        st, counts, lfp, _ = self.net.run(state, self.inst, np.asarray(params, np.float32), n_ms, key,
                                          dbs_amp=np.asarray(amp_uA, np.float32), dbs_freq=130.0, noise=True)
        lfp = np.asarray(lfp, np.float64)
        ok = np.isfinite(lfp).all(1)
        for p in nw.POPS:
            V = np.asarray(st[p]["V"]); ok &= (np.isfinite(V) & (np.abs(V) < 200)).reshape(len(lfp), -1).all(1)
        return st, lfp, ok
