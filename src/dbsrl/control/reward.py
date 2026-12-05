"""Reward (PREREGISTRATION; Phase 0 decision 7):  r_t = -Pb_t - lambda * E_t - mu * |a_t - a_{t-1}|
  Pb_t  normalized beta power: mean squared 13-30 Hz band-passed device signal over the 100 ms step, divided by the
        patient's no-stimulation baseline of the same quantity (calibration window before the episode);
  E_t   normalized energy: (a_t / A_max)^2 (power ~ current^2 at fixed impedance; continuous DBS at A_max = 1);
  |a_t - a_{t-1}| with actions as fractions of A_max.
Main lambda = 0.5, mu = 0.1. The three terms are returned separately and summed."""
from __future__ import annotations

import numpy as np


def reward_terms(pb: np.ndarray, a: np.ndarray, a_prev: np.ndarray, lam: float, mu: float) -> dict:
    beta = -pb
    energy = -lam * a ** 2
    smooth = -mu * np.abs(a - a_prev)
    return {"beta": beta, "energy": energy, "smooth": smooth, "total": beta + energy + smooth}
