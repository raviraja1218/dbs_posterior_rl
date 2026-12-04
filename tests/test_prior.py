"""Phase 2 prior: order, support, density, transforms, population inside the prior."""
import numpy as np

from dbsrl.cohort.prior import Prior
from dbsrl.simulator.network import PARAM_NAMES

PR = Prior()
RNG = np.random.default_rng(0)


def test_order_matches_simulator():
    assert PR.names == PARAM_NAMES


def test_samples_in_support_and_transform_roundtrip():
    x = PR.sample(5000, RNG)
    assert PR.in_support(x).all()
    np.testing.assert_allclose(PR.from_unit(PR.to_unit(x)), x, rtol=1e-10, atol=1e-12)


def test_log_prob_finite_inside_and_minus_inf_outside():
    x = PR.sample(10, RNG)
    assert np.isfinite(PR.log_prob(x)).all()
    y = x.copy(); y[0, 0] = 1.5
    assert PR.log_prob(y)[0] == -np.inf


def test_loguniform_is_uniform_in_log():
    g = PR.sample(20000, RNG)[:, PARAM_NAMES.index("g_stn_gpe")]
    assert abs(np.mean(g < 1.0) - 0.5) < 0.02


def test_population_inside_prior_and_on_has_less_dopamine_loss():
    off, on = PR.sample_population(2000, RNG)
    assert PR.in_support(off).all() and PR.in_support(on).all()
    i = PARAM_NAMES.index("pd")
    assert np.all(on[:, i] < off[:, i]) and off[:, i].min() >= 0.6
    keep = [j for j in range(len(PARAM_NAMES)) if j != i]
    np.testing.assert_array_equal(on[:, keep], off[:, keep])
