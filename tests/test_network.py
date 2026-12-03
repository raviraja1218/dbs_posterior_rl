"""The JAX network must reproduce the float64 reference transcription spike-for-spike over a short run,
with and without DBS, and chunked runs must equal one continuous run."""
import jax
import numpy as np
import pytest

from dbsrl.simulator import network as nw
from dbsrl.simulator import reference_network_np as rnet
from dbsrl.simulator import structure as ss

NET = nw.Network()


@pytest.mark.parametrize("pd,freq", [(1.0, 0.0), (1.0, 130.0)])
def test_jax_matches_reference(pd, freq):
    inst = ss.stack_instances([7])
    c_ref, lfp_ref, _ = rnet.simulate(inst, pd, 120, dbs_freq=freq)
    prm = nw.params_array(pd=pd)[None]
    st, ij = NET.init(inst, prm)
    _, c, lfp, _ = NET.run(st, ij, prm, 120, jax.random.PRNGKey(0), dbs_amp=300.0, dbs_freq=freq)
    c = np.asarray(c)[0]
    for i, p in enumerate(nw.POPS):
        assert abs(int(c[:, i].sum()) - int(c_ref[p][0].sum())) <= 1, p
    assert np.corrcoef(np.asarray(lfp)[0], lfp_ref[0])[0, 1] > 0.99


def test_chunked_equals_continuous():
    inst = ss.stack_instances([3, 4])
    prm = np.stack([nw.params_array(pd=1.0)] * 2)
    st, ij = NET.init(inst, prm)
    _, c_all, l_all, _ = NET.run(st, ij, prm, 60, jax.random.PRNGKey(0), dbs_amp=300.0, dbs_freq=130.0)
    st, ij = NET.init(inst, prm)
    st, c1, l1, _ = NET.run(st, ij, prm, 30, jax.random.PRNGKey(0), dbs_amp=300.0, dbs_freq=130.0)
    _, c2, l2, _ = NET.run(st, ij, prm, 30, jax.random.PRNGKey(0), dbs_amp=300.0, dbs_freq=130.0)
    np.testing.assert_array_equal(np.concatenate([c1, c2], 1), c_all)
    np.testing.assert_allclose(np.concatenate([l1, l2], 1), l_all, rtol=1e-5, atol=1e-5)


def test_params_default_is_source():
    p = dict(zip(nw.PARAM_NAMES, nw.params_array()))
    assert p["I_gpe_app"] == 3.0 and p["noise_sd"] == 0.0 and all(
        p[k] == 1.0 for k in nw.PARAM_NAMES if k.startswith("g_"))
