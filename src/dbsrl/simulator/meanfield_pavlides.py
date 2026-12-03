"""Cortex-basal ganglia mean-field model of Pavlides, Hogan & Bogacz 2015 (PLoS Comput Biol 11:e1004609),
'resonance' model, with parameters from ModelDB 184491 (weights.mat row 2; model_eqs.m), in JAX.

    tau_S S' = F_S( w_CS E(t-T_CS) - w_GS G(t-T_GS) + I_dbs ) - S
    tau_G G' = F_G( w_SG S(t-T_SG) - w_GG G(t-T_GG) - Str ) - G
    tau_E E' = F_E( -w_SC S(t-T_SC) - w_CC I(t-T_CC) + C(t) ) - E
    tau_I I' = F_I( w_CC E(t-T_CC) ) - I
    F(x) = M / (1 + ((M - B)/B) exp(-4x/M))

Project additions, the same as for the Holgado model (CHANGE_LOG): OU fluctuation of the cortical drive
C(t); DBS pulse train on the STN input; LFP proxy w_GS G(t-T_GS) - w_CS E(t-T_CS), which has the same
composition as the spiking proxy (GPe->STN inhibition minus cortical excitation).
Parameter vector (PV_NAMES): log-free scales on the six weights, on C and on Str; noise SD and tau;
DBS gain; scales on tau_S and tau_G. Every scale at 1 reproduces the published fit.
"""
from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

F32 = jnp.float32
# published 'resonance' fit (ModelDB 184491 weights.mat row 2; rescaling as in model_eqs.m)
BASE = dict(wgs=1.32899213, wsg=4.8745458, wgg=0.52520046, C=172.1786941, Str=8.4590612,
            wcs=9.97086866, wsc=8.92585324, wcc=6.16870157, Tcc=4.65066558, tau_e=11.58763256,
            tau_i=13.01733313, Be=17.84646763, Bi=9.86822427, Me=75.7633951, Mi=205.7197875)
FIXED = dict(tau_s=12.8, tau_g=20.0, Ms=300.0, Mg=400.0, Bs=10.0, Bg=20.0,
             Tsg=6.0, Tgs=6.0, Tgg=4.0, Tcs=5.5, Tsc=21.5)
PV_NAMES = ("s_wgs", "s_wsg", "s_wgg", "s_wcs", "s_wsc", "s_wcc", "s_C", "s_Str",
            "noise_sd", "noise_tau_ms", "dbs_gain", "s_tau_s", "s_tau_g")
DEFAULTS = dict(s_wgs=1.0, s_wsg=1.0, s_wgg=1.0, s_wcs=1.0, s_wsc=1.0, s_wcc=1.0, s_C=1.0, s_Str=1.0,
                noise_sd=10.0, noise_tau_ms=10.0, dbs_gain=5.0, s_tau_s=1.0, s_tau_g=1.0)


def F(x, M, B):
    return M / (1.0 + ((M - B) / B) * jnp.exp(-4.0 * x / M))


@functools.lru_cache(maxsize=2)
def _build(dt: float = 0.1):
    per_ms = int(round(1.0 / dt))
    D = {k: int(round(FIXED[k] / dt)) for k in ("Tsg", "Tgs", "Tgg", "Tcs", "Tsc")}
    D["Tcc"] = int(round(BASE["Tcc"] / dt))
    RING = max(D.values()) + 2
    pw = int(round(0.3 / dt))
    b = BASE; f = FIXED

    def init(prm):
        return {"S": jnp.full(RING, F32(f["Bs"])), "G": jnp.full(RING, F32(f["Bg"])),
                "E": jnp.full(RING, F32(b["Be"])), "I": jnp.full(RING, F32(b["Bi"])),
                "ou": F32(0.0), "k": jnp.zeros((), jnp.int32)}

    def run_one(st, prm, dbs_amp, period, key, n_ms):
        p = dict(zip(PV_NAMES, prm))
        w = {k: b[k] * p["s_" + k] for k in ("wgs", "wsg", "wgg", "wcs", "wsc", "wcc")}
        C0, Str = b["C"] * p["s_C"], b["Str"] * p["s_Str"]
        ts, tg = f["tau_s"] * p["s_tau_s"], f["tau_g"] * p["s_tau_g"]
        a_ou = jnp.exp(-dt / p["noise_tau_ms"]); b_ou = jnp.sqrt(1 - a_ou ** 2)

        def one_ms(st, key_ms):
            xi = jax.random.normal(key_ms, (per_ms,), F32)

            def body(st, x):
                k = st["k"]; at = lambda v, d: st[v][(k - d) % RING]
                S, G, E, I = at("S", 0), at("G", 0), at("E", 0), at("I", 0)
                ou = a_ou * st["ou"] + p["noise_sd"] * b_ou * x
                idbs = jnp.where((period > 0) & ((k + 1) % jnp.maximum(period, 1) < pw), p["dbs_gain"] * dbs_amp, F32(0.0))
                Gd, Ed = at("G", D["Tgs"]), at("E", D["Tcs"])
                inS = w["wcs"] * Ed - w["wgs"] * Gd + idbs
                inG = w["wsg"] * at("S", D["Tsg"]) - w["wgg"] * at("G", D["Tgg"]) - Str
                inE = -w["wsc"] * at("S", D["Tsc"]) - w["wcc"] * at("I", D["Tcc"]) + C0 + ou
                inI = w["wcc"] * at("E", D["Tcc"])
                new = {"S": S + dt / ts * (F(inS, f["Ms"], f["Bs"]) - S),
                       "G": G + dt / tg * (F(inG, f["Mg"], f["Bg"]) - G),
                       "E": E + dt / b["tau_e"] * (F(inE, b["Me"], b["Be"]) - E),
                       "I": I + dt / b["tau_i"] * (F(inI, b["Mi"], b["Bi"]) - I)}
                st = {v: st[v].at[(k + 1) % RING].set(new[v]) for v in new} | {"ou": ou, "k": k + 1}
                return st, w["wgs"] * Gd - w["wcs"] * Ed

            st, l = jax.lax.scan(body, st, xi)
            return st, l[-1]

        st, lfp = jax.lax.scan(one_ms, st, jax.random.split(key, n_ms))
        return st, lfp

    return (jax.jit(jax.vmap(init)),
            jax.jit(jax.vmap(run_one, in_axes=(0, 0, 0, 0, 0, None)), static_argnums=(5,)), dt)


class PavlidesModel:
    def __init__(self, dt: float = 0.1):
        self._init, self._run, self.dt = _build(dt)

    def params(self, n: int, **kw) -> np.ndarray:
        d = dict(DEFAULTS); d.update(kw)
        return np.tile(np.array([d[k] for k in PV_NAMES], np.float32), (n, 1))

    def run(self, prm, n_ms, key, dbs_amp=0.0, dbs_freq=0.0, state=None):
        B = prm.shape[0]
        st = state if state is not None else self._init(jnp.asarray(prm))
        freq = np.broadcast_to(np.asarray(dbs_freq, float), (B,))
        period = jnp.asarray(np.where(freq > 0, np.round(1000.0 / np.maximum(freq, 1e-9) / self.dt), 0), jnp.int32)
        amp = jnp.broadcast_to(jnp.asarray(dbs_amp, F32), (B,))
        st, lfp = self._run(st, jnp.asarray(prm), amp, period, jax.random.split(key, B), int(n_ms))
        return st, np.asarray(lfp)
