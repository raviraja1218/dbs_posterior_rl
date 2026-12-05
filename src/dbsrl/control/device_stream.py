"""Streaming version of the locked device layer (src/dbsrl/simulator/recording.py) for closed-loop use.

The Phase 1 device layer acts on a whole recording after simulation. A controller needs it step by step, so the
same components are generated per episode and added chunk by chunk:
  * 1/f background (pink_sd x sigma_ref) and amplifier noise (white_sd x sigma_ref): drawn for the whole episode at
    reset with recording.pink_noise (identical generator), then sliced per 100 ms step;
  * line noise (line_amp x sigma_ref, line_hz, random phase per episode);
  * stimulation artifact: artifact_amp x sigma_ref x (a / A_max) after each pulse, decaying with artifact_tau_ms,
    pulses at k x period on the simulator's time grid counted from episode time 0 (as recording.stim_artifact).
    The artifact scales linearly with the stimulation current (the locked layer has it at the full 300 uA/cm2).
sigma_ref is a property of the model's LFP units: the spiking proxy uses the locked device.sigma_ref (12.0); the
mean-field proxy uses the same definition (median SD of the clean Parkinsonian proxy) measured in step 5.1.
"""
from __future__ import annotations

import numpy as np

from ..simulator.recording import pink_noise


class DeviceStream:
    def __init__(self, dev: dict, sigma_ref: float, fs: float = 1000.0):
        self.dev, self.s, self.fs = dev, float(sigma_ref), fs

    def reset(self, B: int, n_total: int, rngs: list[np.random.Generator]):
        d, s = self.dev, self.s
        self.noise = np.stack([d["pink_sd"] * s * pink_noise(n_total, r) + d["white_sd"] * s * r.standard_normal(n_total)
                               for r in rngs])
        self.phase = np.array([r.uniform(0, 2 * np.pi) for r in rngs])
        self.t0 = 0

    def add(self, lfp: np.ndarray, amp_frac: np.ndarray, period_ms: float) -> np.ndarray:
        """lfp (B, n) clean chunk; amp_frac (B,) stimulation amplitude as a fraction of A_max; returns device chunk."""
        B, n = lfp.shape; d, s = self.dev, self.s
        t_ms = (self.t0 + np.arange(n)) * (1000.0 / self.fs)
        line = d["line_amp"] * s * np.sin(2 * np.pi * d["line_hz"] * t_ms[None, :] / 1000.0 + self.phase[:, None])
        since = np.mod(t_ms, period_ms)                                    # time since the last pulse (ms)
        art = d["artifact_amp"] * s * amp_frac[:, None] * np.exp(-since[None, :] / d["artifact_tau_ms"])
        y = lfp + self.noise[:, self.t0:self.t0 + n] + line + art
        self.t0 += n
        return y
