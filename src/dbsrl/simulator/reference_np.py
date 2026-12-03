"""Reference implementation (NumPy, float64) of the single-cell models, transcribed LITERALLY from
the authors' code (ModelDB 206232, simulate_network_model.m, commit 0addcc04).

Constants are hard-coded here exactly as in the MATLAB source, independently of
configs/phase1_sim.yaml, so a transcription error in the config or in the JAX simulator shows up
as a mismatch in step 1.1. Forward Euler, update order as in the source.
"""
from __future__ import annotations

import numpy as np

exp = np.exp

# ---------------------------------------------------------------- gating functions (verbatim)
gpe_ainf = lambda V: 1 / (1 + exp(-(V + 57) / 2))
gpe_hinf = lambda V: 1 / (1 + exp((V + 58) / 12))
gpe_minf = lambda V: 1 / (1 + exp(-(V + 37) / 10))
gpe_ninf = lambda V: 1 / (1 + exp(-(V + 50) / 14))
gpe_rinf = lambda V: 1 / (1 + exp((V + 70) / 2))
gpe_sinf = lambda V: 1 / (1 + exp(-(V + 35) / 2))
gpe_tauh = lambda V: 0.05 + 0.27 / (1 + exp(-(V + 40) / -12))
gpe_taun = lambda V: 0.05 + 0.27 / (1 + exp(-(V + 40) / -12))
th_hinf = lambda V: 1 / (1 + exp((V + 41) / 4))
th_minf = lambda V: 1 / (1 + exp(-(V + 37) / 7))
th_pinf = lambda V: 1 / (1 + exp(-(V + 60) / 6.2))
th_rinf = lambda V: 1 / (1 + exp((V + 84) / 4))
th_tauh = lambda V: 1 / (0.128 * exp(-(V + 46) / 18) + 4 / (1 + exp(-(V + 23) / 5)))
th_taur = lambda V: 0.15 * (28 + exp(-(V + 25) / 10.5))
alphah = lambda V: 0.128 * exp((-50 - V) / 18)
alpham = lambda V: (0.32 * (54 + V)) / (1 - exp((-54 - V) / 4))
alphan = lambda V: (0.032 * (52 + V)) / (1 - exp((-52 - V) / 5))
alphap = lambda V: (3.209e-4 * (30 + V)) / (1 - exp((-30 - V) / 9))
betah = lambda V: 4 / (1 + exp((-27 - V) / 5))
betan = lambda V: 0.5 * exp((-57 - V) / 40)
betam = lambda V: 0.28 * (V + 27) / ((exp((27 + V) / 5)) - 1)
betap = lambda V: (-3.209e-4 * (30 + V)) / (1 - exp((30 + V) / 9))
stn_ainf = lambda V: 1 / (1 + exp(-(V + 45) / 14.7))
stn_binf = lambda V: 1 / (1 + exp((V + 90) / 7.5))
stn_cinf = lambda V: 1 / (1 + exp(-(V + 30.6) / 5))
stn_d1inf = lambda V: 1 / (1 + exp((V + 60) / 7.5))
stn_d2inf = lambda V: 1 / (1 + exp((V - 0.1) / 0.02))
stn_hinf = lambda V: 1 / (1 + exp((V + 45.5) / 6.4))
stn_minf = lambda V: 1 / (1 + exp(-(V + 40) / 8))
stn_ninf = lambda V: 1 / (1 + exp(-(V + 41) / 14))
stn_pinf = lambda V: 1 / (1 + exp(-(V + 56) / 6.7))
stn_qinf = lambda V: 1 / (1 + exp((V + 85) / 5.8))
stn_rinf = lambda V: 1 / (1 + exp(-(V - 0.17) / 0.08))
stn_taua = lambda V: 1 + 1 / (1 + exp(-(V + 40) / -0.5))
stn_taub = lambda V: 200 / (exp(-(V + 60) / -30) + exp(-(V + 40) / 10))
stn_tauc = lambda V: 45 + 10 / (exp(-(V + 27) / -20) + exp(-(V + 50) / 15))
stn_taud1 = lambda V: 400 + 500 / (exp(-(V + 40) / -15) + exp(-(V + 20) / 20))
stn_tauh = lambda V: 24.5 / (exp(-(V + 50) / -15) + exp(-(V + 50) / 16))
stn_taum = lambda V: 0.2 + 3 / (1 + exp(-(V + 53) / -0.7))
stn_taun = lambda V: 11 / (exp(-(V + 40) / -40) + exp(-(V + 40) / 50))
stn_taup = lambda V: 5 + 0.33 / (exp(-(V + 27) / -10) + exp(-(V + 102) / 15))
stn_tauq = lambda V: 400 / (exp(-(V + 50) / -15) + exp(-(V + 50) / 16))

# STN calcium constants (source)
Kca, Z, F, Cao, R_, T_ = 2e-3, 2, 96485, 2000, 8314, 298
alp = 1 / (Z * F)
con = (R_ * T_) / (Z * F)

CELL_TYPES = ("th", "stn", "gpe", "gpi", "str_d2", "str_d1", "ctx_rs", "ctx_fsi")


def simulate_cell(kind: str, I_ext: np.ndarray, T_ms: float, dt: float = 0.01, pd: float = 0.0,
                  V0: float | None = None, record_every: int = 0):
    """Isolated cell (no synapses) driven by constant extra current I_ext (array of levels).
    Returns spike step indices per level (list of arrays) and optional voltage traces."""
    with np.errstate(all="ignore"):
        return _simulate(kind, np.asarray(I_ext, dtype=np.float64), T_ms, dt, pd, V0, record_every)


def _simulate(kind, I, T_ms, dt, pd, V0, rec):
    L = I.size
    nsteps = int(round(T_ms / dt))
    spikes = [[] for _ in range(L)]
    trace = [] if rec else None

    if kind == "th":
        V = np.full(L, -62.0 if V0 is None else V0); H = th_hinf(V); R = th_rinf(V)
    elif kind == "stn":
        V = np.full(L, -62.0 if V0 is None else V0)
        N, H, M, A, B, C = stn_ninf(V), stn_hinf(V), stn_minf(V), stn_ainf(V), stn_binf(V), stn_cinf(V)
        D2, D1, P, Q, Rr = stn_d2inf(V), stn_d1inf(V), stn_pinf(V), stn_qinf(V), stn_rinf(V)
        Ca = 0.005 * np.ones(L)
    elif kind in ("gpe", "gpi"):
        V = np.full(L, -62.0 if V0 is None else V0)
        N, H, R, CA = gpe_ninf(V), gpe_hinf(V), gpe_rinf(V), 0.1 * np.ones(L)
    elif kind in ("str_d2", "str_d1"):
        V = np.full(L, -63.8 if V0 is None else V0)
        m = alpham(V) / (alpham(V) + betam(V)); h = alphah(V) / (alphah(V) + betah(V))
        n = alphan(V) / (alphan(V) + betan(V)); p = alphap(V) / (alphap(V) + betap(V))
    elif kind in ("ctx_rs", "ctx_fsi"):
        a, b, c, d = (0.02, 0.2, -65, 8) if kind == "ctx_rs" else (0.1, 0.2, -65, 2)
        V = np.full(L, float(c)); U = b * V
    else:
        raise ValueError(kind)

    for k in range(1, nsteps + 1):
        Vold = V
        if kind == "th":
            Il = 0.05 * (V + 70); Ina = 3 * th_minf(V) ** 3 * H * (V - 50)
            Ik = 5 * (0.75 * (1 - H)) ** 4 * (V + 75); It = 5 * th_pinf(V) ** 2 * R * (V - 0)
            h1, th1, r1, tr1 = th_hinf(V), th_tauh(V), th_rinf(V), th_taur(V)
            V = V + dt * (-Il - Ik - Ina - It + 1.2 + I)
            H = H + dt * ((h1 - H) / th1); R = R + dt * ((r1 - R) / tr1)
        elif kind == "stn":
            Ecasn = con * np.log(Cao / Ca)
            Ina = 49 * M ** 3 * H * (V - 60); Ik = 57 * N ** 4 * (V + 90)
            Ia = 5 * A ** 2 * B * (V + 90); IL = 15 * C ** 2 * D1 * D2 * (V - Ecasn)
            It = 5 * P ** 2 * Q * (V - Ecasn); Icak = 1 * Rr ** 2 * (V + 90); Il = 0.35 * (V + 60)
            infs = (stn_ninf(V), stn_hinf(V), stn_minf(V), stn_ainf(V), stn_binf(V), stn_cinf(V),
                    stn_d2inf(V), stn_d1inf(V), stn_pinf(V), stn_qinf(V), stn_rinf(V))
            taus = (stn_taun(V), stn_tauh(V), stn_taum(V), stn_taua(V), stn_taub(V), stn_tauc(V),
                    130.0, stn_taud1(V), stn_taup(V), stn_tauq(V), 2.0)
            V = V + dt * (-Ina - Ik - Ia - IL - It - Icak - Il + I)
            N, H, M, A, B, C, D2, D1, P, Q, Rr = [x + dt * ((xi - x) / tx) for x, xi, tx in
                                                  zip((N, H, M, A, B, C, D2, D1, P, Q, Rr), infs, taus)]
            Ca = Ca + dt * ((-alp * (IL + It)) - (Kca * Ca))
        elif kind in ("gpe", "gpi"):
            Il = 0.1 * (V + 65); Ik = 30 * N ** 4 * (V + 80); Ina = 120 * gpe_minf(V) ** 3 * H * (V - 55)
            It = 0.5 * gpe_ainf(V) ** 3 * R * (V - 120); Ica = 0.15 * gpe_sinf(V) ** 2 * (V - 120)
            Iahp = 10 * (V + 80) * (CA / (CA + 10))
            n3, h3, r3, tn3, th3 = gpe_ninf(V), gpe_hinf(V), gpe_rinf(V), gpe_taun(V), gpe_tauh(V)
            V = V + dt * (-Il - Ik - Ina - It - Ica - Iahp + 3 + I)
            N = N + dt * (0.1 * (n3 - N) / tn3); H = H + dt * (0.05 * (h3 - H) / th3)
            R = R + dt * ((r3 - R) / 30); CA = CA + dt * (1e-4 * (-Ica - It - 15 * CA))
        elif kind in ("str_d2", "str_d1"):
            Ina = 100 * m ** 3 * h * (V - 50); Ik = 80 * n ** 4 * (V + 100); Il = 0.1 * (V + 67)
            Im = (2.6 - 1.1 * pd) * 1 * p * (V + 100)
            Vn = V + (dt / 1) * (-Ina - Ik - Il - Im + I)
            m = m + dt * (alpham(V) * (1 - m) - betam(V) * m); h = h + dt * (alphah(V) * (1 - h) - betah(V) * h)
            n = n + dt * (alphan(V) * (1 - n) - betan(V) * n); p = p + dt * (alphap(V) * (1 - p) - betap(V) * p)
            V = Vn
        else:  # Izhikevich, reset tested on the previous step's voltage (source behaviour)
            Vn = V + dt * ((0.04 * V ** 2) + (5 * V) + 140 - U + I)
            Un = U + dt * (a * ((b * V) - U))
            fired = V >= 30
            Vn = np.where(fired, c, Vn); Un = np.where(fired, U + d, Un)
            for j in np.flatnonzero(fired):
                spikes[j].append(k)
            V, U = Vn, Un

        if kind not in ("ctx_rs", "ctx_fsi"):
            for j in np.flatnonzero((Vold <= -20) & (V > -20)):   # source: diff(v > -20) == 1
                spikes[j].append(k)
        if rec and k % rec == 0:
            trace.append(V.copy())

    out = [np.asarray(s) for s in spikes]
    return (out, np.asarray(trace)) if rec else (out, None)
