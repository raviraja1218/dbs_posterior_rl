"""The exact discrete propagators must reproduce the source's kernel-table sums over stored spikes:
    t_vec = 0:dt:1000;  times = [times; 1] on a spike;  S = sum(syn_func(times));  times = times + 1
"""
import math

import numpy as np
import pytest

from dbsrl.simulator import network as nw
from dbsrl.simulator import neurons as nj
from dbsrl.simulator import reference_network_np as rnet

DT = 0.01


def source_kernel(kind, amp_peak, tau, td):
    t = np.arange(0, 1000 + DT / 2, DT)                  # MATLAB 0:dt:t_a
    if kind == "alpha":
        c = amp_peak / (tau * math.exp(-1))
        return c * (t - td) * np.exp(-(t - td) / tau) * (t >= td - 1e-9)
    taud, taur = tau
    tp = td + (taud * taur) / (taud - taur) * math.log(taud / taur)
    f = 1 / (math.exp(-(tp - td) / taud) - math.exp(-(tp - td) / taur))
    return amp_peak * f * (np.exp(-(t - td) / taud) - np.exp(-(t - td) / taur)) * (t >= td - 1e-9)


def source_sum(kernel, spikes):
    times, out = [], []
    for s in spikes:
        if s:
            times.append(1)
        out.append(sum(kernel[t - 1] for t in times))
        times = [t + 1 for t in times]
    return np.array(out)


SPECS = {  # name: (kind, peak, tau, td) as in the source
    "S7": ("alpha", 0.43, 5.0, 5.0), "S3a": ("biexp", 0.3, (7.7, 0.4), 4.0),
    "S6bn": ("biexp", 0.43, (90.0, 2.0), 5.9), "S2b": ("alpha", 0.43, 5.0, 1.5),
}


@pytest.mark.parametrize("name", list(SPECS))
def test_reference_propagator_equals_source_sum(name):
    kind, peak, tau, td = SPECS[name]
    src = rnet.KERNELS[name][0]
    rng = np.random.default_rng(0)
    spikes = (rng.random(3000) < 0.004).astype(float)
    want = source_sum(source_kernel(kind, peak, tau, td), spikes)
    K = rnet.Kernels((1, 1))
    got = np.array([K.push_and_update({p: (np.array([[s]]) if p == src else np.zeros((1, 1)))
                                       for p in K.ring})[name][0, 0] for s in spikes])
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_jax_kernel_table_matches_reference_constants():
    tab = nw.kernel_table(nj.load_config(), DT)
    for name, (src, kind, amp, tau, td) in rnet.KERNELS.items():
        s2, k2, amp2, q1, q2, D = tab[name]
        assert (s2, k2, D) == (src, kind, int(round(td / DT)))
        np.testing.assert_allclose(amp2, amp * DT if kind == "alpha" else amp, rtol=1e-12)
