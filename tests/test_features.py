"""Step 3.1 unit tests: hand-made signals only (they never enter data/ or results)."""
import numpy as np
import pytest

from dbsrl.features import (BP_FEATURES, FEATURES, band_power_features, features, features_window, log_spectrum,
                            log_spectrum_window)
from dbsrl.features.bursts import burst_features
from dbsrl.features.spectral import spectral_features

FS = 1000.0


def aperiodic(n, chi, seed):
    """Noise with power spectrum ~ f^-chi (amplitude shaping in the Fourier domain), unit SD."""
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS); f[0] = f[1]
    x = np.fft.irfft(X * f ** (-chi / 2), n)
    return (x - x.mean()) / x.std()


def sine(n, hz, amp):
    return amp * np.sin(2 * np.pi * hz * np.arange(n) / FS)


IE = FEATURES.index("aperiodic_exponent")


@pytest.mark.parametrize("chi", [1.0, 1.5, 2.0])
def test_exponent_unbiased_on_4s_windows(chi):
    """A single 4 s window is noisy (SD ~0.1); over 20 windows the estimate must be unbiased within 0.05."""
    est = [features_window(aperiodic(int(4 * FS), chi, seed=2000 + s))[IE] for s in range(20)]
    assert abs(np.mean(est) - chi) < 0.05


@pytest.mark.parametrize("chi", [1.0, 1.5, 2.0])
def test_exponent_recovered_on_60s(chi):
    for s in range(3):
        assert abs(features(aperiodic(int(60 * FS), chi, seed=3000 + s))[IE] - chi) < 0.15


@pytest.mark.parametrize("seconds", [4, 60])
@pytest.mark.parametrize("hz", [15.0, 20.0, 25.0])
def test_peak_frequency_recovered(hz, seconds):
    n = int(seconds * FS)
    s = spectral_features(aperiodic(n, 1.5, seed=int(hz) + seconds) + sine(n, hz, 0.5))
    assert s["has_peak"]
    assert abs(s["beta_peak_freq"] - hz) <= 1.0
    assert abs(s["aperiodic_exponent"] - 1.5) < 0.2
    assert s["r2"] > 0.9


def test_peak_power_increases_with_amplitude():
    n = int(4 * FS); base = aperiodic(n, 1.5, seed=3)
    p = [spectral_features(base + sine(n, 20, a))["beta_peak_power"] for a in (0.2, 0.5, 1.0)]
    assert p[0] < p[1] < p[2]


def test_no_peak_rule_gives_finite_values():
    v, e = features_window(aperiodic(int(4 * FS), 1.5, seed=7), return_extra=True)
    assert np.isfinite(v).all()
    assert 13 <= v[FEATURES.index("beta_peak_freq")] <= 30


def irregular_bursts(seconds, seed):
    """20 Hz bursts of random length (150-600 ms, Hann envelope) separated by random gaps (0.3-1.2 s),
    on top of weak aperiodic noise. Returns the signal and the planted amplitude envelope."""
    rng = np.random.default_rng(seed); n = int(seconds * FS); env = np.zeros(n); t = 0.3
    while t < seconds - 1:
        L = int(rng.uniform(150, 600)); i = int(t * FS); env[i:i + L] = np.hanning(L)
        t += L / FS + rng.uniform(0.3, 1.2)
    return env * np.sin(2 * np.pi * 20 * np.arange(n) / FS) + 0.05 * aperiodic(n, 1.0, seed), env


def envelope_truth(env, seconds):
    """Bursts defined on the PLANTED envelope with the same 75th-percentile rule."""
    above = env > np.percentile(env, 75)
    e = np.diff(above.astype(int), prepend=0, append=0)
    d = np.flatnonzero(e == -1) - np.flatnonzero(e == 1)
    return len(d) / seconds, d.mean()


@pytest.mark.parametrize("seed", range(5))
def test_burst_rate_and_duration_match_planted_envelope(seed):
    x, env = irregular_bursts(30, seed)
    rate, dur = envelope_truth(env, 30)
    b = burst_features(x)
    assert abs(b["burst_rate_hz"] - rate) <= 0.1 * rate
    assert abs(b["burst_mean_dur_ms"] - dur) <= 0.15 * dur


def test_no_bursts_gives_zero_not_nan():
    b = burst_features(np.zeros(4000) + 1e-3 * np.sin(2 * np.pi * 50 * np.arange(4000) / FS))
    assert np.isfinite([b["burst_rate_hz"], b["burst_mean_dur_ms"]]).all()


def test_window_median_for_60s():
    x = aperiodic(int(60 * FS), 1.5, seed=11) + sine(int(60 * FS), 22, 0.3)
    v, e = features(x, return_extra=True)
    assert e["n_windows"] == 15
    w = np.array([features_window(x[i * 4000:(i + 1) * 4000]) for i in range(15)])
    np.testing.assert_allclose(v, np.median(w, axis=0))
    assert v.shape == (len(FEATURES),) and np.isfinite(v).all()


def test_log_spectrum_shape_and_median():
    x = aperiodic(int(8 * FS), 1.5, seed=12)
    assert log_spectrum_window(x[:4000]).shape == (100,)
    np.testing.assert_allclose(log_spectrum(x), np.median([log_spectrum_window(x[:4000]),
                                                           log_spectrum_window(x[4000:])], axis=0))


@pytest.mark.parametrize("bad", [np.zeros(4000), np.full(4000, np.nan), np.ones((2, 4000))])
def test_degenerate_input_raises(bad):
    with pytest.raises(ValueError):
        features_window(bad)


def test_too_short_raises():
    with pytest.raises(ValueError):
        features(aperiodic(3000, 1.5, seed=1))


def test_band_power_features():
    v = band_power_features(np.array([10.0, 100.0, 1000.0]))
    assert BP_FEATURES == ("bp_log_mean", "bp_log_sd")
    np.testing.assert_allclose(v, [2.0, 1.0])
    for bad in (np.array([1.0]), np.array([1.0, -1.0]), np.array([1.0, np.nan])):
        with pytest.raises(ValueError):
            band_power_features(bad)
