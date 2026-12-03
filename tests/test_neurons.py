"""JAX single cells must reproduce the literal reference port spike-for-spike over a short run."""
import numpy as np
import pytest

from dbsrl.simulator import neurons as nj
from dbsrl.simulator import reference_np as rn

CFG = nj.load_config()


@pytest.mark.parametrize("kind,pd", [("th", 0), ("stn", 0), ("gpe", 0), ("gpi", 0),
                                     ("str_d2", 0), ("str_d1", 1), ("ctx_rs", 0), ("ctx_fsi", 0)])
def test_spike_counts_match_reference(kind, pd):
    I = np.array([0.0, 6.0, 12.0])
    counts, _ = nj.run_isolated(kind, I, nj.cell_params(CFG, kind, pd=pd), n_ms=300)
    ref, _ = rn.simulate_cell(kind, I, 300.0, pd=pd)
    got = np.asarray(counts).sum(1)
    want = np.array([len(s) for s in ref])
    assert np.all(np.abs(got - want) <= 1), (got, want)


def test_no_nan_under_strong_input():
    for kind in nj.CELL_TYPES:
        _, tr = nj.run_isolated(kind, np.array([-20.0, 40.0]), nj.cell_params(CFG, kind), n_ms=100,
                                rec_every=100)
        assert np.isfinite(np.asarray(tr)).all(), kind


def test_singularity_limits_are_finite():
    V = np.array([-54.0, -52.0, -30.0, -27.0], dtype=np.float32)
    assert all(np.isfinite(np.asarray(r)).all() for r in nj._msn_rates(V))
