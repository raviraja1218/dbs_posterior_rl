"""Device-realism layer: hand-made test signals (allowed only in tests/)."""
import numpy as np

from dbsrl.evaluation import quicklook as q
from dbsrl.simulator import neurons as nj
from dbsrl.simulator import recording as rec

DEV = nj.load_config()["device"]


def test_pink_noise_has_1_over_f_slope():
    x = rec.pink_noise(60000, np.random.default_rng(0))
    f, P = q.welch_psd(x)
    m = (f >= 2) & (f <= 100)
    slope = np.polyfit(np.log10(f[m]), np.log10(P[m]), 1)[0]
    assert -1.2 < slope < -0.8


def test_recording_limit_and_line_noise():
    y = rec.device_recording(np.zeros(70000), DEV, np.random.default_rng(1))
    assert y.size == 60000
    f, P = q.welch_psd(y)
    assert q.peak_freq(f, P, (40, 60)) == 50


def test_artifact_follows_pulses():
    a = rec.stim_artifact(1000, 1000.0, 130.0, amp=1.0, tau_ms=2.0)
    f, P = q.welch_psd(a - a.mean(), win_s=1.0)
    assert q.peak_freq(f, P, (100, 200)) == 130


def test_band_power_stream_rate():
    t, p = rec.band_power_stream(np.random.default_rng(2).standard_normal(10000), DEV)
    assert np.allclose(np.diff(t), 0.5) and p.size == 19
