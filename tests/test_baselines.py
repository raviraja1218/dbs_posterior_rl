"""Unit tests for the classical controllers (src/dbsrl/control/baselines.py) on a stub environment."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.control.baselines import BaselineBank  # noqa: E402


class Stub:
    def __init__(self, B):
        self.cal_pb = np.tile(np.linspace(0.5, 1.5, 20), (B, 1))     # smoothed percentiles span ~0.6-1.4
        self.pb_hist = np.ones((B, 10))


def test_continuous_and_single_threshold():
    env = Stub(3)
    bank = BaselineBank([{"controller": "continuous", "A": 0.4}, {"controller": "single", "p_hi": 75, "A": 0.8},
                         {"controller": "single", "p_hi": 75, "A": 0.8}])
    bank.reset(env)
    env.pb_hist[1] = 2.0; env.pb_hist[2] = 0.2                       # above / below threshold
    a = bank.act(env)
    assert np.allclose(a, [0.4, 0.8, 0.0])


def test_dual_threshold_ramps_and_stays_in_range():
    env = Stub(1); bank = BaselineBank([{"controller": "dual", "p_lo": 25, "p_hi": 75, "rho": 0.3}]); bank.reset(env)
    env.pb_hist[:] = 5.0
    a = [bank.act(env)[0] for _ in range(5)]
    assert np.allclose(a, [0.3, 0.6, 0.9, 1.0, 1.0])
    env.pb_hist[:] = 0.0
    b = [bank.act(env)[0] for _ in range(5)]
    assert np.allclose(b, [0.7, 0.4, 0.1, 0.0, 0.0])
    env.pb_hist[:] = 1.0                                             # between thresholds: hold
    assert bank.act(env)[0] == 0.0


def test_pi_increases_with_error_and_is_clipped():
    env = Stub(1); bank = BaselineBank([{"controller": "pi", "p_hi": 50, "kp": 1.0, "ki": 2.0}]); bank.reset(env)
    env.pb_hist[:] = 1.6
    a = [bank.act(env)[0] for _ in range(30)]
    assert a[1] > a[0] and max(a) <= 1.0 and a[-1] == 1.0
    env.pb_hist[:] = 0.0
    assert bank.act(env)[0] < a[-1]


def test_cap_limits_dual_and_pi():
    env = Stub(2)
    bank = BaselineBank([{"controller": "dual", "p_lo": 25, "p_hi": 75, "rho": 0.3, "cap": 0.25},
                         {"controller": "pi", "p_hi": 50, "kp": 2.0, "ki": 2.0, "cap": 0.1}])
    bank.reset(env); env.pb_hist[:] = 5.0
    a = np.array([bank.act(env) for _ in range(10)])
    assert np.isclose(a[:, 0].max(), 0.25) and np.isclose(a[:, 1].max(), 0.1)
