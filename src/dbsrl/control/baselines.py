"""Classical closed-loop DBS controllers (Phase 5 step 5.3), vectorized: every environment of a batch can run a
different controller and setting (per-environment parameter arrays), so one batch tunes several settings at once.

All controllers act on the smoothed normalized beta s_t = mean of the last 4 Pb values (400 ms), and set thresholds
relative to the patient's own no-stimulation calibration (percentiles of the smoothed calibration series), as aDBS
thresholds are set in the clinic. Actions are fractions of A_max (300 uA/cm2), 130 Hz fixed.
  0 continuous     a = A_c                                                   (continuous 130 Hz DBS)
  1 single         a = A_on if s > theta(p_hi) else 0                        (Little et al. 2013)
  2 dual           a += rho if s > theta(p_hi); a -= rho if s < theta(p_lo); a in [0, cap]   (Velisar et al. 2019)
  3 PI             e = s - theta(p_hi); I += e * 0.1 s (anti-windup: Ki*I in [0, cap]); a = clip(Kp e + Ki I, 0, cap)
  cap (amplitude ceiling for dual and PI) defaults to 1 (= A_max).
"""
from __future__ import annotations

import numpy as np

KIND = {"continuous": 0, "single": 1, "dual": 2, "pi": 3}
SMOOTH = 4


def _smooth_series(x: np.ndarray, n: int = SMOOTH) -> np.ndarray:
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    return (c[:, n:] - c[:, :-n]) / n


class BaselineBank:
    def __init__(self, settings: list[dict]):
        g = lambda k, d=0.0: np.array([float(s.get(k, d)) for s in settings])
        self.kind = np.array([KIND[s["controller"]] for s in settings])
        self.A, self.p_lo, self.p_hi = g("A", 1.0), g("p_lo", 50), g("p_hi", 75)
        self.rho, self.kp, self.ki = g("rho", 0.1), g("kp", 1.0), g("ki", 1.0)
        self.cap = g("cap", 1.0)

    def reset(self, env):
        cs = _smooth_series(env.cal_pb)
        self.th_lo = np.array([np.percentile(c, p) for c, p in zip(cs, self.p_lo)])
        self.th_hi = np.array([np.percentile(c, p) for c, p in zip(cs, self.p_hi)])
        self.a = np.zeros(len(self.kind)); self.I = np.zeros(len(self.kind))

    def act(self, env) -> np.ndarray:
        s = env.pb_hist[:, -SMOOTH:].mean(1); k = self.kind
        a = np.where(k == 0, self.A, 0.0)
        a = np.where(k == 1, np.where(s > self.th_hi, self.A, 0.0), a)
        dual = np.clip(self.a + self.rho * ((s > self.th_hi).astype(float) - (s < self.th_lo).astype(float)), 0, self.cap)
        a = np.where(k == 2, dual, a)
        e = s - self.th_hi
        self.I = np.where(k == 3, np.clip(self.I + e * 0.1, 0.0, self.cap / np.maximum(self.ki, 1e-9)), self.I)
        a = np.where(k == 3, np.clip(self.kp * e + self.ki * self.I, 0, self.cap), a)
        self.a = a
        return a
