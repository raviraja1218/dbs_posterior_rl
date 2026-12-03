"""Provisional analysis helpers for Phase 1 validation ONLY.

The locked feature pipeline for the paper is built in Phase 3 (src/dbsrl/features/).
Nothing here is used to compute posterior-inference features.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

BETA = (13.0, 30.0)
SOURCE_BAND = (7.0, 35.0)   # band integrated in Kumaravelu et al. 2016 (GPi spike spectra)


def welch_psd(x: np.ndarray, fs: float = 1000.0, win_s: float = 1.0):
    """Welch PSD along the last axis; 1 s Hann windows, 50% overlap. Returns f, P."""
    x = np.asarray(x, dtype=np.float64)
    nper = int(round(win_s * fs))
    f, P = signal.welch(x - x.mean(axis=-1, keepdims=True), fs=fs, nperseg=nper,
                        noverlap=nper // 2, axis=-1)
    return f, P


def band_power(f: np.ndarray, P: np.ndarray, band=BETA) -> np.ndarray:
    m = (f >= band[0]) & (f <= band[1])
    return np.trapezoid(P[..., m], f[m], axis=-1)


def peak_freq(f: np.ndarray, P: np.ndarray, band=(1.0, 100.0)) -> np.ndarray:
    m = (f >= band[0]) & (f <= band[1])
    return f[m][np.argmax(P[..., m], axis=-1)]


def spikes_to_rate(spike_counts_ms: np.ndarray) -> np.ndarray:
    """Population spike counts per 1 ms bin (..., T) -> rate signal in spikes/s, for spike spectra."""
    return np.asarray(spike_counts_ms, dtype=np.float64) * 1000.0


def firing_rate_hz(spike_counts_ms: np.ndarray, n_cells: int) -> float:
    """Mean rate per cell from population counts per 1 ms bin."""
    c = np.asarray(spike_counts_ms)
    return float(c.sum() / n_cells / (c.shape[-1] / 1000.0))


def fooof_fit(f: np.ndarray, P: np.ndarray, freq_range=(1.0, 100.0), max_n_peaks: int = 4) -> dict:
    """FOOOF (fooof 1.1.1) fit of one spectrum: aperiodic offset/exponent, strongest peak in BETA, R^2."""
    from fooof import FOOOF
    fm = FOOOF(max_n_peaks=max_n_peaks, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, freq_range)
    offset, exponent = fm.aperiodic_params_
    peaks = fm.peak_params_  # rows: center freq, power above aperiodic, bandwidth
    in_beta = peaks[(peaks[:, 0] >= BETA[0]) & (peaks[:, 0] <= BETA[1])] if peaks.size else peaks
    beta_peak = in_beta[np.argmax(in_beta[:, 1])] if len(in_beta) else None
    return {
        "offset": float(offset),
        "exponent": float(exponent),
        "r2": float(fm.r_squared_),
        "beta_peak_freq": None if beta_peak is None else float(beta_peak[0]),
        "beta_peak_power": None if beta_peak is None else float(beta_peak[1]),
        "all_peaks": peaks.tolist(),
    }


def beta_bursts(x: np.ndarray, fs: float = 1000.0, band=BETA, pct: float = 75.0) -> dict:
    """Bursts = beta-envelope segments above the 75th percentile (Tinkhauser et al. 2017).
    Returns burst rate (per s) and mean duration (ms). 1-D input."""
    b, a = signal.butter(4, band, btype="bandpass", fs=fs)
    env = np.abs(signal.hilbert(signal.filtfilt(b, a, np.asarray(x, dtype=np.float64))))
    above = env > np.percentile(env, pct)
    edges = np.diff(above.astype(int), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    durs_ms = (ends - starts) / fs * 1000.0
    return {
        "burst_rate_hz": float(len(durs_ms) / (len(x) / fs)),
        "burst_mean_dur_ms": float(durs_ms.mean()) if len(durs_ms) else 0.0,
        "frac_long_400ms": float((durs_ms > 400).mean()) if len(durs_ms) else 0.0,
    }


def six_features(x: np.ndarray, fs: float = 1000.0) -> dict:
    """The six pre-registered features, provisional version (Phase 1 forward check only)."""
    f, P = welch_psd(x, fs)
    ff = fooof_fit(f, P)
    bb = beta_bursts(x, fs)
    return {
        "beta_peak_power": ff["beta_peak_power"],
        "beta_peak_freq": ff["beta_peak_freq"],
        "aperiodic_exponent": ff["exponent"],
        "aperiodic_offset": ff["offset"],
        "burst_rate_hz": bb["burst_rate_hz"],
        "burst_mean_dur_ms": bb["burst_mean_dur_ms"],
        "fooof_r2": ff["r2"],
    }
