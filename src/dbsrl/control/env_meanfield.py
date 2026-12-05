"""Simulator backend: the locked Holgado 2010 mean-field model (src/dbsrl/simulator/meanfield.py), DBS gain 5
(locked, calibrated to the spiking 130 Hz effect in step 1.5). One compiled chunk function (fixed batch and chunk
length), state carried between chunks."""
from __future__ import annotations

import jax
import numpy as np

from ..simulator.meanfield import MeanField


class MeanFieldBackend:
    def __init__(self, cfg_path=None):
        self.mf = MeanField(cfg_path); self.dt = self.mf.dt

    def default_params(self, B: int, **kw) -> np.ndarray:
        return self.mf.params(B, **kw)

    @staticmethod
    def key(seed: int, k: int):
        return jax.random.fold_in(jax.random.PRNGKey(seed), k)

    def init(self, params):
        return self.mf._init(jax.numpy.asarray(params))

    def run(self, state, params, amp_uA, key, n_ms):
        st, lfp, S, G = self.mf.run(params, n_ms, key, dbs_amp=np.asarray(amp_uA, np.float32), dbs_freq=130.0, state=state)
        ok = np.isfinite(lfp).all(1) & np.isfinite(S).reshape(len(lfp), -1).all(1) & np.isfinite(G).reshape(len(lfp), -1).all(1)
        return st, lfp.astype(np.float64), ok
