"""Batched closed-loop DBS environment (Gymnasium-style vector API), independent of the simulator backend.

Episode timeline (control step = 100 ms):
  reset: 1 s burn-in, no stimulation, not recorded -> 2 s no-stimulation calibration through the device layer:
         baseline beta = mean per-step beta power over the 20 calibration steps (the patient's clinic recording);
         aperiodic offset reference = offset of the last calibration second.
  step:  action a in [0, 1] (fraction of A_max = 300 uA/cm2; 130 Hz, 0.3 ms pulses, frequency fixed); values outside
         [0, 1] are clipped and counted (safety-limit hits); simulate 100 ms; device layer; observation; reward.
  An episode is truncated after T steps (training 100 = 10 s, evaluation 300 = 30 s). A non-finite simulator output
  or blow-up terminates that environment's episode and is logged in info['failed'] (never dropped silently).
Observation (13 numbers, + optional 20-number posterior summary appended as context):
  log10 Pb of the last 10 steps (clipped to [-3, 3]), aperiodic exponent, aperiodic offset minus the calibration
  offset, previous action.
Seeding: reset(seed) fixes everything: per-environment numpy generators from SeedSequence([seed, i]) for the device
layer, and a JAX key PRNGKey(seed) folded with the chunk counter for the simulator.
"""
from __future__ import annotations

import numpy as np

from .device_stream import DeviceStream
from .observation import BetaFilter, aperiodic
from .reward import reward_terms


class BatchedDBSEnv:
    OBS_DIM = 13

    def __init__(self, backend, params: np.ndarray, dev: dict, sigma_ref: float, episode_steps: int = 100,
                 lam: float = 0.5, mu: float = 0.1, a_max_uA: float = 300.0, dbs_freq: float = 130.0,
                 step_ms: int = 100, burn_s: float = 1.0, calib_s: float = 2.0, context: np.ndarray | None = None):
        self.be, self.params = backend, np.asarray(params, np.float32)
        self.B = self.params.shape[0]
        self.T, self.lam, self.mu = int(episode_steps), float(lam), float(mu)
        self.a_max, self.freq, self.n = float(a_max_uA), float(dbs_freq), int(step_ms)
        self.n_burn, self.n_cal = int(round(burn_s * 1000 / step_ms)), int(round(calib_s * 1000 / step_ms))
        self.dev = DeviceStream(dev, sigma_ref)
        dt = backend.dt
        self.period_ms = round(1000.0 / dbs_freq / dt) * dt
        self.context = None if context is None else np.asarray(context, np.float32)
        self.obs_dim = self.OBS_DIM + (0 if context is None else self.context.shape[1])

    # ------------------------------------------------------------------ internals
    def _chunk(self, a: np.ndarray):
        self.state, lfp, ok = self.be.run(self.state, self.params, a * self.a_max, self.be.key(self.seed, self.k), self.n)
        self.k += 1
        return lfp, ok

    def _obs(self):
        lpb = np.clip(np.log10(np.maximum(self.pb_hist, 1e-30)), -3, 3)
        expo, off = aperiodic(self.buf)
        o = np.concatenate([lpb, expo[:, None], (off - self.off_ref)[:, None], self.a_prev[:, None]], 1)
        if self.context is not None:
            o = np.concatenate([o, self.context], 1)
        return np.where(self.failed[:, None], 0.0, o).astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int):
        self.seed, self.k, self.t = int(seed), 0, 0
        rngs = [np.random.default_rng(np.random.SeedSequence([self.seed, i])) for i in range(self.B)]
        self.state = self.be.init(self.params)
        zero = np.zeros(self.B)
        self.failed = np.zeros(self.B, bool)
        for _ in range(self.n_burn):
            _, ok = self._chunk(zero); self.failed |= ~ok
        self.dev.reset(self.B, (self.n_cal + self.T) * self.n, rngs)
        self.bf = BetaFilter(self.B)
        self.buf = np.zeros((self.B, 1000)); p_cal = []
        for _ in range(self.n_cal):
            lfp, ok = self._chunk(zero); self.failed |= ~ok
            y = self.dev.add(np.nan_to_num(lfp), zero, self.period_ms)
            self.buf = np.concatenate([self.buf[:, self.n:], y], 1)
            p_cal.append(self.bf.power(y))
        p_cal = np.stack(p_cal, 1)
        self.baseline = p_cal.mean(1)
        self.cal_pb = p_cal / self.baseline[:, None]                      # calibration Pb series (for baselines)
        self.pb_hist = p_cal[:, -10:] / self.baseline[:, None]
        self.off_ref = aperiodic(self.buf)[1]
        self.a_prev = zero.copy()
        self.clip_count = np.zeros(self.B, int)
        return self._obs(), {"baseline_beta": self.baseline.copy(), "failed": self.failed.copy()}

    def step(self, action: np.ndarray):
        raw = np.asarray(action, np.float64).reshape(self.B)
        a = np.clip(raw, 0.0, 1.0); clipped = (raw < 0) | (raw > 1)
        self.clip_count += clipped
        lfp, ok = self._chunk(a)
        newly = ~ok & ~self.failed; self.failed |= ~ok
        y = self.dev.add(np.nan_to_num(lfp), a, self.period_ms)
        self.buf = np.concatenate([self.buf[:, self.n:], y], 1)
        pb = self.bf.power(y) / self.baseline
        terms = reward_terms(pb, a, self.a_prev, self.lam, self.mu)
        for key in terms:
            terms[key] = np.where(self.failed, 0.0, terms[key])
        self.pb_hist = np.concatenate([self.pb_hist[:, 1:], pb[:, None]], 1)
        self.a_prev = a; self.t += 1
        trunc = np.full(self.B, self.t >= self.T)
        info = {"terms": terms, "pb": np.where(self.failed, np.nan, pb), "energy": a ** 2, "action": a,
                "clipped": clipped, "failed": self.failed.copy(), "newly_failed": newly}
        return self._obs(), terms["total"].astype(np.float64), self.failed.copy(), trunc, info
