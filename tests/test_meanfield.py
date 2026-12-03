"""Mean-field model: activation function, healthy vs PD behaviour, DBS path."""
import jax
import numpy as np

from dbsrl.evaluation import quicklook as q
from dbsrl.simulator.meanfield import F, MeanField

MF = MeanField()


def test_activation_function_properties():
    assert abs(float(F(0.0, 300.0, 17.0)) - 17.0) < 1e-4          # rate with no input = B
    assert float(F(1e4, 300.0, 17.0)) > 299.0                       # saturates at M


def test_pd_oscillates_more_than_healthy():
    bp = {}
    for pd in (0.0, 1.0):
        _, l, S, G = MF.run(MF.params(2, pd=pd), 3000, jax.random.PRNGKey(0))
        assert np.isfinite(l).all() and np.isfinite(S).all() and np.isfinite(G).all()
        f, P = q.welch_psd(l[:, 500:])
        bp[pd] = q.band_power(f, P, (7, 35)).mean()
    assert bp[1.0] > 2 * bp[0.0]


def test_dbs_path_runs_and_chunks():
    p = MF.params(2, pd=1.0)
    st, l1, _, _ = MF.run(p, 200, jax.random.PRNGKey(1), dbs_amp=300.0, dbs_freq=130.0)
    _, l2, _, _ = MF.run(p, 200, jax.random.PRNGKey(2), dbs_amp=100.0, dbs_freq=130.0, state=st)
    assert np.isfinite(l1).all() and np.isfinite(l2).all()
