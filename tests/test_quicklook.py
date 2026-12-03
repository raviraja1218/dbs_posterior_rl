"""Unit tests for the provisional Phase 1 analysis helpers.
Hand-made test signals are allowed ONLY here (Execution Plan rule)."""
import numpy as np
import pytest

from dbsrl.evaluation import quicklook as q

FS = 1000.0


def _sine(freq, dur_s=10.0, amp=1.0, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * FS)) / FS
    return amp * np.sin(2 * np.pi * freq * t) + noise * rng.standard_normal(t.size)


def test_peak_frequency_recovered():
    f, P = q.welch_psd(_sine(20.0))
    assert abs(q.peak_freq(f, P) - 20.0) <= 1.0


def test_band_power_ratio_detects_beta():
    f, P1 = q.welch_psd(_sine(20.0, amp=1.0))
    _, P0 = q.welch_psd(_sine(20.0, amp=0.0))
    assert q.band_power(f, P1) / q.band_power(f, P0) > 2.0


def test_fooof_recovers_exponent_and_peak():
    f = np.arange(1, 101, 0.5)
    exp_true, off_true = 1.5, 2.0
    P = 10 ** (off_true - exp_true * np.log10(f)) * (1 + 3 * np.exp(-0.5 * ((f - 20) / 2) ** 2))
    r = q.fooof_fit(f, P)
    assert abs(r["exponent"] - exp_true) < 0.1
    assert r["beta_peak_freq"] is not None and abs(r["beta_peak_freq"] - 20) <= 1.0
    assert r["r2"] > 0.9


def test_bursts_known_structure():
    t = np.arange(int(10 * FS)) / FS
    gate = ((t % 2.0) < 0.5).astype(float)          # 5 bursts of 500 ms in 10 s
    x = gate * np.sin(2 * np.pi * 20 * t) + 0.05 * np.random.default_rng(1).standard_normal(t.size)
    r = q.beta_bursts(x)
    assert 4 <= r["burst_rate_hz"] * 10 <= 6
    assert 300 <= r["burst_mean_dur_ms"] <= 600


def test_firing_rate():
    counts = np.zeros(2000); counts[::100] = 10       # 10 cells, 20 population events in 2 s
    assert q.firing_rate_hz(counts, n_cells=10) == pytest.approx(10.0)
