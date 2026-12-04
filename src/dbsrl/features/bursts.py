"""Beta bursts (Tinkhauser et al. 2017): 13-30 Hz band-pass (4th-order Butterworth, zero phase), Hilbert
amplitude envelope, threshold at the 75th percentile of the envelope of the same recording. A burst is a run
of consecutive samples above threshold. Returns burst rate (bursts per s) and mean burst duration (ms).
A recording with no complete burst gets rate 0 and duration 0 (never NaN)."""
from __future__ import annotations

import numpy as np
from scipy import signal

BETA = (13.0, 30.0)
PCT = 75.0


def beta_envelope(x: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    sos = signal.butter(4, BETA, btype="bandpass", fs=fs, output="sos")
    return np.abs(signal.hilbert(signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))))


def burst_features(x: np.ndarray, fs: float = 1000.0) -> dict:
    env = beta_envelope(x, fs)
    above = env > np.percentile(env, PCT)
    edges = np.diff(above.astype(np.int8), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    dur_ms = (ends - starts) / fs * 1000.0
    return {"burst_rate_hz": float(len(dur_ms) / (len(env) / fs)),
            "burst_mean_dur_ms": float(dur_ms.mean()) if len(dur_ms) else 0.0}
