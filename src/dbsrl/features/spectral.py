"""Spectral features: Welch PSD -> FOOOF (fooof 1.1.1) -> beta peak power/frequency, aperiodic exponent/offset.

Settings are the Phase 1 settings (evaluation/quicklook.fooof_fit) used by the Phase 2 forward check F1:
Welch 1 s Hann windows, 50% overlap; FOOOF 1-100 Hz, fixed aperiodic mode, at most 4 peaks, other FOOOF
settings at their defaults. No-peak rule (Phase 2 F1, CHANGE_LOG): if no FOOOF peak is centred in 13-30 Hz,
beta peak power and frequency are the maximum of the aperiodic-removed log10 spectrum in 13-30 Hz and its
frequency.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import signal

BETA = (13.0, 30.0)
FIT_RANGE = (1.0, 100.0)
MAX_PEAKS = 4


def welch_psd(x: np.ndarray, fs: float = 1000.0, win_s: float = 1.0):
    x = np.asarray(x, dtype=np.float64)
    n = int(round(win_s * fs))
    return signal.welch(x - x.mean(), fs=fs, nperseg=n, noverlap=n // 2)


def spectral_features(x: np.ndarray, fs: float = 1000.0) -> dict:
    """Returns beta_peak_power (log10 above aperiodic), beta_peak_freq (Hz), aperiodic_exponent,
    aperiodic_offset, r2 and has_peak (False = no-peak rule used). Raises ValueError on degenerate input."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or np.std(x) == 0:
        raise ValueError("recording must be 1-D, finite and non-constant")
    f, P = welch_psd(x, fs)
    m = (f >= FIT_RANGE[0]) & (f <= FIT_RANGE[1])
    if not (P[m] > 0).all():
        raise ValueError("PSD has zero bins in the fit range")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fooof import FOOOF
        fm = FOOOF(max_n_peaks=MAX_PEAKS, aperiodic_mode="fixed", verbose=False)
        fm.fit(f, P, list(FIT_RANGE))
    if not fm.has_model:
        raise ValueError("FOOOF fit failed")
    off, expo = (float(v) for v in fm.aperiodic_params_)
    pk = fm.peak_params_
    inb = pk[(pk[:, 0] >= BETA[0]) & (pk[:, 0] <= BETA[1])] if pk.size else np.zeros((0, 3))
    if len(inb):
        bf, bp = (float(v) for v in inb[np.argmax(inb[:, 1])][:2])
    else:
        fb = (fm.freqs >= BETA[0]) & (fm.freqs <= BETA[1])
        flat = fm.power_spectrum - (off - np.log10(fm.freqs ** expo))
        k = int(np.argmax(flat[fb]))
        bf, bp = float(fm.freqs[fb][k]), float(flat[fb][k])
    return {"beta_peak_power": bp, "beta_peak_freq": bf, "aperiodic_exponent": expo, "aperiodic_offset": off,
            "r2": float(fm.r_squared_), "has_peak": bool(len(inb))}
