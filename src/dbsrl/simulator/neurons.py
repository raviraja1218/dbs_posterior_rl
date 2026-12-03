"""JAX single-cell models of Kumaravelu et al. 2016, with parameters read from configs/phase1_sim.yaml.

Design (Phase 1 plan):
  * forward Euler (source method, CHANGE_LOG D3), float32;
  * every cell type exposes init(V0) -> state and step(state, I, prm, dt) -> (state, spiked);
    the same step functions are reused by the network in step 1.2 (I = synaptic + external current);
  * removable singularities of the striatal rate functions (0/0 at V = -54, -52, -30, -27 mV)
    are replaced by their analytic limits; the source would return NaN there (never hit in practice).
"""
from __future__ import annotations

import functools
import pathlib

import jax
import jax.numpy as jnp
import yaml

F32 = jnp.float32
ROOT = pathlib.Path(__file__).resolve().parents[3]
CELL_TYPES = ("th", "stn", "gpe", "gpi", "str_d2", "str_d1", "ctx_rs", "ctx_fsi")
IZH = ("ctx_rs", "ctx_fsi")


def load_config(path: str | pathlib.Path = ROOT / "configs/phase1_sim.yaml") -> dict:
    return yaml.safe_load(pathlib.Path(path).read_text())


def sig(x):
    return 1.0 / (1.0 + jnp.exp(x))


def _lin_over_exp(u, c, k):
    """c*u / (1 - exp(-u/k)), limit c*k at u = 0."""
    safe = jnp.where(jnp.abs(u) < 1e-6, 1.0, u)
    return jnp.where(jnp.abs(u) < 1e-6, c * k, c * safe / (1.0 - jnp.exp(-safe / k)))


# ------------------------------------------------------------------ parameters
def cell_params(cfg: dict, kind: str, pd: float = 0.0) -> dict:
    P = cfg["populations"]
    if kind in ("str_d2", "str_d1"):
        p = dict(P["str"]); p["gm_eff"] = (2.6 - 1.1 * pd) * p["gm"]
    elif kind in IZH:
        p = dict(P[kind]["izh"])
    else:
        p = dict(P[kind])
    if kind == "stn":
        k = cfg["constants"]["stn_calcium"]
        p.update(con=k["R"] * k["T"] / (k["Z"] * k["F"]), alp=1.0 / (k["Z"] * k["F"]),
                 Cao=k["Cao"], Ca0=k["Ca0"], Kca=k["Kca"])
    return {k: v for k, v in p.items() if isinstance(v, (int, float))}


# ------------------------------------------------------------------ thalamus
def th_init(V):
    return dict(V=V, H=sig((V + 41) / 4), R=sig((V + 84) / 4))


def th_step(s, I, p, dt):
    V, H, R = s["V"], s["H"], s["R"]
    Il = p["gl"] * (V - p["El"])
    Ina = p["gna"] * sig(-(V + 37) / 7) ** 3 * H * (V - p["Ena"])
    Ik = p["gk"] * (0.75 * (1 - H)) ** 4 * (V - p["Ek"])
    It = p["gt"] * sig(-(V + 60) / 6.2) ** 2 * R * (V - p["Et"])
    tauh = 1 / (0.128 * jnp.exp(-(V + 46) / 18) + 4 / (1 + jnp.exp(-(V + 23) / 5)))
    taur = 0.15 * (28 + jnp.exp(-(V + 25) / 10.5))
    Vn = V + dt * (-Il - Ik - Ina - It + p["Iapp"] + I)
    return dict(V=Vn, H=H + dt * (sig((V + 41) / 4) - H) / tauh,
                R=R + dt * (sig((V + 84) / 4) - R) / taur)


# ------------------------------------------------------------------ STN
def _stn_inf_tau(V):
    inf = dict(N=sig(-(V + 41) / 14), H=sig((V + 45.5) / 6.4), M=sig(-(V + 40) / 8),
               A=sig(-(V + 45) / 14.7), B=sig((V + 90) / 7.5), C=sig(-(V + 30.6) / 5),
               D2=sig((V - 0.1) / 0.02), D1=sig((V + 60) / 7.5), P=sig(-(V + 56) / 6.7),
               Q=sig((V + 85) / 5.8), R=sig(-(V - 0.17) / 0.08))
    e = jnp.exp
    tau = dict(N=11 / (e((V + 40) / 40) + e(-(V + 40) / 50)),
               H=24.5 / (e((V + 50) / 15) + e(-(V + 50) / 16)),
               M=0.2 + 3 / (1 + e((V + 53) / 0.7)),
               A=1 + 1 / (1 + e((V + 40) / 0.5)),
               B=200 / (e((V + 60) / 30) + e(-(V + 40) / 10)),
               C=45 + 10 / (e((V + 27) / 20) + e(-(V + 50) / 15)),
               D2=jnp.full_like(V, 130.0),
               D1=400 + 500 / (e((V + 40) / 15) + e(-(V + 20) / 20)),
               P=5 + 0.33 / (e((V + 27) / 10) + e(-(V + 102) / 15)),
               Q=400 / (e((V + 50) / 15) + e(-(V + 50) / 16)),
               R=jnp.full_like(V, 2.0))
    return inf, tau


def stn_init(V, p):
    inf, _ = _stn_inf_tau(V)
    return dict(V=V, Ca=jnp.full_like(V, p["Ca0"]), **inf)


def stn_step(s, I, p, dt):
    V = s["V"]
    Eca = p["con"] * jnp.log(p["Cao"] / s["Ca"])
    Ina = p["gna"] * s["M"] ** 3 * s["H"] * (V - p["Ena"])
    Ik = p["gk"] * s["N"] ** 4 * (V - p["Ek"])
    Ia = p["ga"] * s["A"] ** 2 * s["B"] * (V - p["Ek"])
    IL = p["gL"] * s["C"] ** 2 * s["D1"] * s["D2"] * (V - Eca)
    It = p["gt"] * s["P"] ** 2 * s["Q"] * (V - Eca)
    Icak = p["gcak"] * s["R"] ** 2 * (V - p["Ek"])
    Il = p["gl"] * (V - p["El"])
    inf, tau = _stn_inf_tau(V)
    out = {g: s[g] + dt * (inf[g] - s[g]) / tau[g] for g in inf}
    out["V"] = V + dt * (-Ina - Ik - Ia - IL - It - Icak - Il + p["Iapp"] + I)
    out["Ca"] = s["Ca"] + dt * (-p["alp"] * (IL + It) - p["Kca"] * s["Ca"])
    return out


# ------------------------------------------------------------------ GPe / GPi
def gp_init(V):
    return dict(V=V, N=sig(-(V + 50) / 14), H=sig((V + 58) / 12), R=sig((V + 70) / 2),
                CA=jnp.full_like(V, 0.1))


def gp_step(s, I, p, dt):
    V, N, H, R, CA = s["V"], s["N"], s["H"], s["R"], s["CA"]
    Il = p["gl"] * (V - p["El"])
    Ik = p["gk"] * N ** 4 * (V - p["Ek"])
    Ina = p["gna"] * sig(-(V + 37) / 10) ** 3 * H * (V - p["Ena"])
    It = p["gt"] * sig(-(V + 57) / 2) ** 3 * R * (V - p["Eca"])
    Ica = p["gca"] * sig(-(V + 35) / 2) ** 2 * (V - p["Eca"])
    Iahp = p["gahp"] * (V - p["Ek"]) * (CA / (CA + p["k1"]))
    tau = 0.05 + 0.27 / (1 + jnp.exp((V + 40) / 12))
    ph = (0.1, 0.05, 1.0)  # phi N, H, R (config: populations.gpe.phi)
    return dict(V=V + dt * (-Il - Ik - Ina - It - Ica - Iahp + p["Iapp"] + I),
                N=N + dt * ph[0] * (sig(-(V + 50) / 14) - N) / tau,
                H=H + dt * ph[1] * (sig((V + 58) / 12) - H) / tau,
                R=R + dt * ph[2] * (sig((V + 70) / 2) - R) / 30.0,
                CA=CA + dt * 1e-4 * (-Ica - It - p["kca"] * CA))


# ------------------------------------------------------------------ striatal MSN
def _msn_rates(V):
    am = _lin_over_exp(V + 54, 0.32, 4.0)
    bm = _lin_over_exp(-(V + 27), 0.28, 5.0)            # 0.28*u/(exp(u/5)-1), u = V+27
    ah = 0.128 * jnp.exp((-50 - V) / 18)
    bh = 4 / (1 + jnp.exp((-27 - V) / 5))
    an = _lin_over_exp(V + 52, 0.032, 5.0)
    bn = 0.5 * jnp.exp((-57 - V) / 40)
    ap = _lin_over_exp(V + 30, 3.209e-4, 9.0)
    bp = _lin_over_exp(-(V + 30), 3.209e-4, 9.0)        # -c*u/(1-exp(u/9)) = c*(-u)/(1-exp(-(-u)/9))
    return am, bm, ah, bh, an, bn, ap, bp


def msn_init(V):
    am, bm, ah, bh, an, bn, ap, bp = _msn_rates(V)
    return dict(V=V, m=am / (am + bm), h=ah / (ah + bh), n=an / (an + bn), p=ap / (ap + bp))


def msn_step(s, I, p, dt):
    V, m, h, n, q = s["V"], s["m"], s["h"], s["n"], s["p"]
    Ina = p["gna"] * m ** 3 * h * (V - p["Ena"])
    Ik = p["gk"] * n ** 4 * (V - p["Ek"])
    Il = p["gl"] * (V - p["El"])
    Im = p["gm_eff"] * q * (V - p["Em"])
    am, bm, ah, bh, an, bn, ap, bp = _msn_rates(V)
    return dict(V=V + dt * (-Ina - Ik - Il - Im + p["Iapp"] + I),
                m=m + dt * (am * (1 - m) - bm * m), h=h + dt * (ah * (1 - h) - bh * h),
                n=n + dt * (an * (1 - n) - bn * n), p=q + dt * (ap * (1 - q) - bp * q))


# ------------------------------------------------------------------ Izhikevich cortex
def izh_init(V, p):
    return dict(V=jnp.full_like(V, p["c"]), U=jnp.full_like(V, p["b"] * p["c"]))


def izh_step(s, I, p, dt):
    V, U = s["V"], s["U"]
    fired = V >= 30.0                      # source checks the previous step's voltage
    Vn = V + dt * (0.04 * V ** 2 + 5 * V + 140 - U + I)
    Un = U + dt * (p["a"] * (p["b"] * V - U))
    return dict(V=jnp.where(fired, p["c"], Vn), U=jnp.where(fired, U + p["d"], Un)), fired


# ------------------------------------------------------------------ dispatch
def init_cell(kind, V0, p):
    V0 = jnp.asarray(V0, F32)
    if kind == "th": return th_init(V0)
    if kind == "stn": return stn_init(V0, p)
    if kind in ("gpe", "gpi"): return gp_init(V0)
    if kind in ("str_d2", "str_d1"): return msn_init(V0)
    if kind in IZH: return izh_init(V0, p)
    raise ValueError(kind)


def step_cell(kind, s, I, p, dt, thr=-20.0):
    """One forward-Euler step. Returns (new_state, spiked) with spiked as in the source."""
    if kind in IZH:
        return izh_step(s, I, p, dt)
    f = {"th": th_step, "stn": stn_step, "gpe": gp_step, "gpi": gp_step,
         "str_d2": msn_step, "str_d1": msn_step}[kind]
    new = f(s, I, p, dt)
    return new, (s["V"] <= thr) & (new["V"] > thr)


@functools.partial(jax.jit, static_argnames=("kind", "n_ms", "dt", "rec_every"))
def run_isolated(kind, I_levels, p, n_ms, dt=0.01, V0=None, rec_every=0):
    """Isolated cells, one per current level, for n_ms ms.
    Returns spike counts per 1 ms bin [L, n_ms] and, if rec_every > 0, V every rec_every steps."""
    I = jnp.asarray(I_levels, F32)
    if V0 is None:
        V0 = -63.8 if kind in ("str_d2", "str_d1") else -62.0
    s0 = init_cell(kind, jnp.full_like(I, V0), {k: F32(v) for k, v in p.items()})
    pj = {k: F32(v) for k, v in p.items()}
    per_ms = int(round(1.0 / dt))

    def one_step(carry, _):
        s, cnt = carry
        s, spk = step_cell(kind, s, I, pj, F32(dt))
        return (s, cnt + spk.astype(jnp.int32)), (s["V"] if rec_every else None)

    def one_ms(s, _):
        (s, cnt), vs = jax.lax.scan(one_step, (s, jnp.zeros_like(I, jnp.int32)), None, length=per_ms)
        rec = vs[rec_every - 1::rec_every] if rec_every else None
        return s, (cnt, rec)

    _, (counts, recs) = jax.lax.scan(one_ms, s0, None, length=n_ms)
    trace = recs.reshape(-1, I.shape[0]) if rec_every else None
    return counts.T, trace
