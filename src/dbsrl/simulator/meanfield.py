"""Mean-field STN-GPe model (Nevado Holgado, Terry & Bogacz 2010, J Neurosci 30:12340), in JAX.

    tau_S dS/dt = F_S( w_CS*Ctx(t) - w_GS*G(t - T_GS) + I_dbs(t) ) - S
    tau_G dG/dt = F_G( w_SG*S(t - T_SG) - w_GG*G(t - T_GG) - w_XG*Str ) - G
    F(x) = M / (1 + ((M - B)/B) * exp(-4x/M))        (form as in ModelDB 184491, model_eqs.m)

Weights move linearly from their healthy to their Parkinsonian values with pd in [0, 1]
(Holgado's scaling factor K; the paper gives the formula only as an image, so linear is assumed).
Project additions (configs/phase1_sim.yaml, meanfield.project), recorded in CHANGE_LOG step 1.5:
  * Ornstein-Uhlenbeck fluctuation of the cortical input (aperiodic background, beta bursts);
  * DBS as a pulse train added to the STN input, the same frequency/pulse-width convention as the
    spiking model (the rate model's analogue of Holgado's stimulation input);
  * LFP proxy with the same composition as the spiking proxy: GPe->STN inhibition minus cortical
    excitation, w_GS*G(t - T_GS) - w_CS*Ctx(t), sampled at 1 kHz.
Euler integration at dt_mf, delays held in ring buffers; batched with vmap; chunked like network.py.
"""
from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import neurons as nj

F32 = jnp.float32
MF_PARAM_NAMES = ("pd", "w_scale_sg", "w_scale_gs", "w_scale_gg", "w_scale_cs", "w_scale_xg",
                  "ctx_noise_sd", "dbs_gain", "ctx_ou_tau_ms", "tau_scale_S", "tau_scale_G")


def mf_params_array(**kw) -> np.ndarray:
    d = dict(pd=0.0, w_scale_sg=1.0, w_scale_gs=1.0, w_scale_gg=1.0, w_scale_cs=1.0, w_scale_xg=1.0,
             ctx_noise_sd=None, dbs_gain=None, ctx_ou_tau_ms=None, tau_scale_S=1.0, tau_scale_G=1.0)
    d.update(kw)
    return d


def F(x, M, B):
    return M / (1.0 + ((M - B) / B) * jnp.exp(-4.0 * x / M))


@functools.lru_cache(maxsize=4)
def _build(cfg_path: str):
    cfg = nj.load_config(cfg_path)["meanfield"]
    dt = float(cfg["dt_ms"]); per_ms = int(round(1.0 / dt))
    D = {k: int(round(v / dt)) for k, v in cfg["delays_ms"].items()}
    RING = max(D.values()) + 2
    wh, wp = cfg["weights_healthy"], cfg["weights_pd"]
    tS, tG = float(cfg["tau_S_ms"]), float(cfg["tau_G_ms"])
    MS, BS, MG, BG = (float(cfg[k]) for k in ("M_S", "B_S", "M_G", "B_G"))
    ctx0, strv = float(cfg["ctx"]), float(cfg["str"])
    pw = int(round(float(cfg["project"]["dbs_pulse_width_ms"]) / dt))
    wnames = ("sg", "gs", "gg", "cs", "xg")

    def weights(prm):
        pd = prm[0]
        return {n: (wh[n] + pd * (wp[n] - wh[n])) * prm[1 + i] for i, n in enumerate(wnames)}

    def init(prm):
        S0, G0 = F32(BS), F32(BG)
        return {"S": jnp.full(RING, S0), "G": jnp.full(RING, G0), "ou": F32(0.0), "k": jnp.zeros((), jnp.int32)}

    def run_one(st, prm, dbs_amp, period, key, n_ms):
        w = weights(prm); sd, gain = prm[6], prm[7]
        a_ou = jnp.exp(-dt / prm[8]); b_ou = jnp.sqrt(1.0 - a_ou ** 2)
        tSx, tGx = tS * prm[9], tG * prm[10]                    # time constants (fit freedom, CHANGE_LOG 1.5-F3)

        def one_ms(st, key_ms):
            xi = jax.random.normal(key_ms, (per_ms,), F32)

            def body(st, x):
                k = st["k"]; S, G = st["S"][k % RING], st["G"][k % RING]
                Gd_gs = st["G"][(k - D["gs"]) % RING]; Sd_sg = st["S"][(k - D["sg"]) % RING]
                Gd_gg = st["G"][(k - D["gg"]) % RING]
                ou = a_ou * st["ou"] + sd * b_ou * x       # stationary SD = ctx_noise_sd
                ctx = ctx0 + ou
                idbs = jnp.where((period > 0) & ((k + 1) % jnp.maximum(period, 1) < pw), gain * dbs_amp, F32(0.0))
                Sn = S + dt / tSx * (F(w["cs"] * ctx - w["gs"] * Gd_gs + idbs, MS, BS) - S)
                Gn = G + dt / tGx * (F(w["sg"] * Sd_sg - w["gg"] * Gd_gg - w["xg"] * strv, MG, BG) - G)
                lfp = w["gs"] * Gd_gs - w["cs"] * ctx
                st = {"S": st["S"].at[(k + 1) % RING].set(Sn), "G": st["G"].at[(k + 1) % RING].set(Gn),
                      "ou": ou, "k": k + 1}
                return st, lfp

            st, lfps = jax.lax.scan(body, st, xi)
            k = st["k"]
            return st, (lfps[-1], st["S"][k % RING], st["G"][k % RING])

        st, (lfp, S, G) = jax.lax.scan(one_ms, st, jax.random.split(key, n_ms))
        return st, lfp, S, G

    v_init = jax.jit(jax.vmap(init))
    v_run = jax.jit(jax.vmap(run_one, in_axes=(0, 0, 0, 0, 0, None)), static_argnums=(5,))
    return v_init, v_run, dt, cfg


class MeanField:
    def __init__(self, cfg_path=None):
        self._init, self._run, self.dt, self.cfg = _build(str(cfg_path or (nj.ROOT / "configs/phase1_sim.yaml")))

    def params(self, n: int, **kw) -> np.ndarray:
        d = mf_params_array(**kw)
        if d["ctx_noise_sd"] is None: d["ctx_noise_sd"] = self.cfg["project"]["ctx_noise_sd"]
        if d["dbs_gain"] is None: d["dbs_gain"] = self.cfg["project"]["dbs_gain"]
        if d["ctx_ou_tau_ms"] is None: d["ctx_ou_tau_ms"] = self.cfg["project"]["ctx_ou_tau_ms"]
        return np.tile(np.array([d[k] for k in MF_PARAM_NAMES], np.float32), (n, 1))

    def run(self, prm: np.ndarray, n_ms: int, key, dbs_amp=0.0, dbs_freq=0.0, state=None):
        B = prm.shape[0]
        st = state if state is not None else self._init(jnp.asarray(prm))
        freq = np.broadcast_to(np.asarray(dbs_freq, float), (B,))
        period = jnp.asarray(np.where(freq > 0, np.round(1000.0 / np.maximum(freq, 1e-9) / self.dt), 0), jnp.int32)
        amp = jnp.broadcast_to(jnp.asarray(dbs_amp, F32), (B,))
        st, lfp, S, G = self._run(st, jnp.asarray(prm), amp, period, jax.random.split(key, B), int(n_ms))
        return st, np.asarray(lfp), np.asarray(S), np.asarray(G)
