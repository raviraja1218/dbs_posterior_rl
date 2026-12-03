"""Random network instance of Kumaravelu et al. 2016 (one 'network seed').

The source draws, once per run: initial voltages, 15 random permutations for intra-cortical and
intra-striatal wiring, sparse STN->GPe and STN->GPi projections, and per-cell conductances. This
module draws the same quantities with numpy's Generator. The distributions follow the source, but
the random streams differ from MATLAB's, so the two can only be compared statistically.
"""
from __future__ import annotations

import numpy as np

N = 10


def make_instance(seed: int, n: int = N) -> dict[str, np.ndarray]:
    if n != 10:
        raise ValueError("source code hard-codes randperm(10, k); n must be 10")
    rng = np.random.default_rng(seed)
    inst = {
        # initial voltages (source: -62 + 5*randn for TH/STN/GPe/GPi, -63.8 + 5*randn for striatum)
        "V0_th": -62 + 5 * rng.standard_normal(n), "V0_stn": -62 + 5 * rng.standard_normal(n),
        "V0_gpe": -62 + 5 * rng.standard_normal(n), "V0_gpi": -62 + 5 * rng.standard_normal(n),
        "V0_d2": -63.8 + 5 * rng.standard_normal(n), "V0_d1": -63.8 + 5 * rng.standard_normal(n),
        # 15 permutations: all..dll (D2 GABA), ell..hll (FSI->RS), ill..lll (RS->FSI), mll..oll (D1 GABA)
        "perm": np.stack([rng.permutation(n) for _ in range(15)]).astype(np.int32),
        "gcorsna": 0.3 * rng.random(n), "gcorsnn": 0.003 * rng.random(n),
        "gcordrstr_jitter": 0.001 * rng.random(n), "ggege": 1.0 * rng.random(n),
    }
    gsngen = np.zeros(n); gsngen[rng.permutation(n)[:2]] = 0.002 * rng.random(2)
    gsngea = np.zeros(n); gsngea[rng.permutation(n)[:2]] = 0.3 * rng.random(2)
    gsngi = np.zeros(n); gsngi[rng.permutation(n)[:5]] = 0.15
    inst.update(gsngen=gsngen, gsngea=gsngea, gsngi=gsngi)
    return inst


def stack_instances(seeds) -> dict[str, np.ndarray]:
    insts = [make_instance(int(s)) for s in seeds]
    return {k: np.stack([d[k] for d in insts]) for k in insts[0]}
