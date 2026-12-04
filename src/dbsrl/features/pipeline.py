"""Feature pipeline (step 3.1). Definitions fixed before any feature is computed (CHANGE_LOG step 3.1):

Unit of analysis: a 4 s window, the length of every simulation-bank item.
  * features_window(x): the six pre-registered features of one 4 s window, in FEATURES order.
  * log_spectrum_window(x): log10 Welch PSD, 1-100 Hz (1 Hz bins, 100 values): input of the CNN alternative.
Patient recordings (60 s): split into 15 non-overlapping 4 s windows (0-4, 4-8, ... 56-60 s); the window
features are reduced by the per-feature MEDIAN across windows (log spectrum: median per frequency bin). The
NPE is trained on single 4 s windows, so its posterior width reflects 4 s worth of data; using the median of
15 windows is conservative (it does not make the posterior narrower than 4 s of data supports).
Band-power-only variant (Phase 7 ablation): the device's 2 Hz beta-power stream (1 s windows). Features:
mean and SD of log10 beta power over the stream (BP_FEATURES); for a 4 s bank item the stream is computed
the same way as on the device (recording.band_power_stream).
"""
from __future__ import annotations

import numpy as np

from .bursts import burst_features
from .spectral import spectral_features, welch_psd

FEATURES = ("beta_peak_power", "beta_peak_freq", "aperiodic_exponent", "aperiodic_offset", "burst_rate_hz",
            "burst_mean_dur_ms")
BP_FEATURES = ("bp_log_mean", "bp_log_sd")
WINDOW_S = 4.0
FS = 1000.0


def features_window(x: np.ndarray, fs: float = FS, return_extra: bool = False):
    s = spectral_features(x, fs)
    b = burst_features(x, fs)
    v = np.array([s["beta_peak_power"], s["beta_peak_freq"], s["aperiodic_exponent"], s["aperiodic_offset"],
                  b["burst_rate_hz"], b["burst_mean_dur_ms"]], dtype=np.float64)
    return (v, {"r2": s["r2"], "has_peak": s["has_peak"]}) if return_extra else v


def log_spectrum_window(x: np.ndarray, fs: float = FS) -> np.ndarray:
    f, P = welch_psd(x, fs)
    m = (f >= 1) & (f <= 100)
    return np.log10(P[m])


def _windows(x: np.ndarray, fs: float = FS) -> np.ndarray:
    n = int(WINDOW_S * fs)
    x = np.asarray(x, dtype=np.float64)
    k = len(x) // n
    if k < 1:
        raise ValueError(f"recording shorter than one {WINDOW_S:g} s window")
    return x[: k * n].reshape(k, n)


def features(x: np.ndarray, fs: float = FS, return_extra: bool = False):
    """Six features of a recording of any length >= 4 s: median over its non-overlapping 4 s windows."""
    rows, extra = [], []
    for w in _windows(x, fs):
        v, e = features_window(w, fs, return_extra=True)
        rows.append(v); extra.append(e)
    v = np.median(np.array(rows), axis=0)
    if return_extra:
        return v, {"n_windows": len(rows), "r2_median": float(np.median([e["r2"] for e in extra])),
                   "has_peak_share": float(np.mean([e["has_peak"] for e in extra]))}
    return v


def log_spectrum(x: np.ndarray, fs: float = FS) -> np.ndarray:
    return np.median(np.array([log_spectrum_window(w, fs) for w in _windows(x, fs)]), axis=0)


def band_power_features(stream: np.ndarray) -> np.ndarray:
    """Band-power-only variant: mean and SD of log10 beta power of the device stream."""
    s = np.asarray(stream, dtype=np.float64)
    if s.size < 2 or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("band-power stream must have >= 2 finite positive samples")
    ls = np.log10(s)
    return np.array([ls.mean(), ls.std(ddof=1)])
