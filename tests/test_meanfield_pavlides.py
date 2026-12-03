"""Pavlides 2015 cortex-BG model: published fit runs, oscillates, robust fit adapter handles degenerate input."""
import jax
import numpy as np

from dbsrl.evaluation import meanfield_fit as mff
from dbsrl.simulator.meanfield_pavlides import PavlidesModel

PM = PavlidesModel()


def test_published_fit_runs_finite_with_noise():
    _, l = PM.run(PM.params(2), 2000, jax.random.PRNGKey(0))
    assert np.isfinite(l).all() and l.std() > 0


def test_dbs_path_and_chunks():
    p = PM.params(2)
    st, l1 = PM.run(p, 200, jax.random.PRNGKey(1), dbs_amp=300.0, dbs_freq=130.0)
    _, l2 = PM.run(p, 200, jax.random.PRNGKey(2), dbs_amp=50.0, dbs_freq=130.0, state=st)
    assert np.isfinite(l1).all() and np.isfinite(l2).all()


def test_degenerate_signal_scores_as_failed():
    f = mff._safe_features(np.zeros(5000))
    assert mff.norm_err(f, f) is None
