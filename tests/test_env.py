"""Unit tests for the Phase 5 control layer (reward, observation, streaming device layer, determinism)."""
import sys
import pathlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.control.reward import reward_terms  # noqa: E402
from dbsrl.control.observation import BetaFilter, aperiodic  # noqa: E402
from dbsrl.control.device_stream import DeviceStream  # noqa: E402
from dbsrl.simulator.recording import pink_noise  # noqa: E402

DEV = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "configs/phase1_sim.yaml").read_text())["device"]


def test_reward_terms_sum_and_values():
    pb, a, ap = np.array([1.0, 0.5]), np.array([1.0, 0.0]), np.array([0.0, 0.0])
    t = reward_terms(pb, a, ap, lam=0.5, mu=0.1)
    assert np.allclose(t["beta"], [-1.0, -0.5]) and np.allclose(t["energy"], [-0.5, 0.0])
    assert np.allclose(t["smooth"], [-0.1, 0.0]) and np.allclose(t["total"], t["beta"] + t["energy"] + t["smooth"])


def test_beta_filter_selects_beta():
    t = np.arange(2000) / 1000.0
    x = np.stack([np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 60 * t)])
    bf = BetaFilter(2); bf.power(x[:, :1000]); p = bf.power(x[:, 1000:])
    assert p[0] > 0.3 and p[1] < 0.01 * p[0]


def test_beta_filter_state_carried():
    rng = np.random.default_rng(0); x = rng.standard_normal((1, 1000))
    a = BetaFilter(1); whole = a.power(x)
    b = BetaFilter(1); parts = np.concatenate([b.power(x[:, i:i + 100]) for i in range(0, 1000, 100)])
    from scipy import signal
    from dbsrl.control.observation import _SOS
    y = signal.sosfilt(_SOS, x, axis=1)
    assert np.allclose(parts, (y.reshape(1, 10, 100) ** 2).mean(2)[0]) and np.isclose(whole[0], (y ** 2).mean())


def test_aperiodic_exponent_recovered():
    rng = np.random.default_rng(1)
    pink = np.stack([pink_noise(1000, rng) for _ in range(20)])                     # power ~ 1/f
    brown = np.cumsum(rng.standard_normal((20, 1000)), 1)                            # power ~ 1/f^2
    assert abs(np.median(aperiodic(pink)[0]) - 1.0) < 0.2
    assert abs(np.median(aperiodic(brown)[0]) - 2.0) < 0.3


def test_device_stream_no_artifact_without_stimulation():
    ds = DeviceStream(DEV, 12.0); rngs = [np.random.default_rng(i) for i in range(2)]
    ds.reset(2, 1000, rngs); lfp = np.zeros((2, 100))
    y0 = ds.add(lfp, np.zeros(2), 7.69)
    ds2 = DeviceStream(DEV, 12.0); ds2.reset(2, 1000, [np.random.default_rng(i) for i in range(2)])
    y1 = ds2.add(lfp, np.ones(2), 7.69)
    art = y1 - y0
    assert np.allclose(art[:, 0], DEV["artifact_amp"] * 12.0)                       # pulse at t = 0
    assert art.min() >= 0 and art.max() <= DEV["artifact_amp"] * 12.0 + 1e-9


def test_meanfield_env_deterministic_and_terms():
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_meanfield import MeanFieldBackend
    be = MeanFieldBackend()
    def run(seed):
        env = BatchedDBSEnv(be, be.default_params(2, pd=1.0), DEV, 370.0, episode_steps=5, burn_s=0.2, calib_s=1.0)
        o, _ = env.reset(seed); out = [o]
        for k in range(5):
            o, r, te, tr, inf = env.step(np.array([0.3, 1.0]))
            out += [o, r[None, :]]
            assert np.allclose(inf["terms"]["total"], inf["terms"]["beta"] + inf["terms"]["energy"] + inf["terms"]["smooth"])
        assert tr.all()
        return np.concatenate([x.ravel() for x in out])
    a, b, c = run(9_000_900), run(9_000_900), run(9_000_901)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
