"""Device-realism layer (Report module A): turns the clean 1 kHz LFP proxy into what a sensing
implant would record, plus the band-power-only streaming variant.

All noise levels are fixed multiples of sigma_ref (configs/phase1_sim.yaml, device.sigma_ref), the
typical SD of the clean PD proxy. Noise is therefore absolute, as in a real amplifier, and does not
rescale per recording. Runs on NumPy after simulation; the simulator itself stays noise-free here.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-SD noise with 1/f power spectrum (amplitude ~ f^-1/2), via spectral shaping."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return (x - x.mean()) / x.std()


def stim_artifact(n: int, fs: float, dbs_freq: float, amp: float, tau_ms: float, dt_ms: float = 0.01) -> np.ndarray:
    """Exponentially decaying artifact after each pulse; pulse k starts at k*period (simulator timing)."""
    out = np.zeros(n)
    if dbs_freq <= 0:
        return out
    period_ms = round(1000.0 / dbs_freq / dt_ms) * dt_ms
    t = np.arange(n) / fs * 1000.0
    onsets = np.arange(0.0, t[-1] + period_ms, period_ms)
    idx = np.searchsorted(onsets, t, side="right") - 1          # last pulse at or before each sample
    since = t - onsets[np.clip(idx, 0, None)]
    return amp * np.exp(-since / tau_ms)


def device_recording(lfp: np.ndarray, dev: dict, rng: np.random.Generator, fs: float = 1000.0,
                     dbs_freq: float = 0.0) -> np.ndarray:
    """lfp: clean 1 kHz proxy (1-D). Returns the device recording, at most dev['max_s'] seconds long."""
    x = np.asarray(lfp, dtype=np.float64)[: int(dev["max_s"] * fs)]
    x = x - x.mean()
    n, s = x.size, dev["sigma_ref"]
    t = np.arange(n) / fs
    y = (x + dev["pink_sd"] * s * pink_noise(n, rng)
           + dev["white_sd"] * s * rng.standard_normal(n)
           + dev["line_amp"] * s * np.sin(2 * np.pi * dev["line_hz"] * t + rng.uniform(0, 2 * np.pi))
           + stim_artifact(n, fs, dbs_freq, dev["artifact_amp"] * s, dev["artifact_tau_ms"]))
    return y


def band_power_stream(rec: np.ndarray, dev: dict, fs: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    """Band-power-only variant: beta power in sliding windows (dev['bp_window_s']) updated at
    dev['bp_rate_hz'], as commercial sensing implants stream. Returns (times_s, power)."""
    win = int(dev["bp_window_s"] * fs); hop = int(fs / dev["bp_rate_hz"])
    lo, hi = dev["bp_band_hz"]
    times, pw = [], []
    for start in range(0, rec.size - win + 1, hop):
        f, P = signal.welch(rec[start:start + win], fs=fs, nperseg=win)
        m = (f >= lo) & (f <= hi)
        pw.append(np.trapezoid(P[m], f[m])); times.append((start + win) / fs)
    return np.asarray(times), np.asarray(pw)
