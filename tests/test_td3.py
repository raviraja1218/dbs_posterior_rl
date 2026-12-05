"""TD3 learns a trivial 1-step task: reward = -(a - 0.7)^2 regardless of observation."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl.rl.td3 import TD3, ReplayBuffer  # noqa: E402


def test_td3_learns_target_action():
    rng = np.random.default_rng(0); agent = TD3(2, hidden=(32, 32), seed=0, lr=1e-3); buf = ReplayBuffer(2, 5000, "cpu")
    for it in range(1500):
        o = rng.normal(size=(8, 2)).astype(np.float32)
        u = np.clip(agent.act_u(o) + rng.normal(0, 0.3, 8), -1, 1) if it > 100 else rng.uniform(-1, 1, 8)
        r = -(TD3.to_action(u) - 0.7) ** 2
        buf.add_batch(o, u[:, None], r[:, None], o, np.ones((8, 1)))
        if it > 100:
            agent.update(buf, 64, rng)
    a = TD3.to_action(agent.act_u(rng.normal(size=(16, 2)).astype(np.float32)))
    assert abs(a.mean() - 0.7) < 0.08
