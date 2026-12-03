"""JAX network of Kumaravelu et al. 2016, batched over network instances, run in chunks.

  * cells: the step functions validated in step 1.1 (src/dbsrl/simulator/neurons.py);
  * synapses: exact discrete propagators for the source's delayed alpha / bi-exponential kernels,
    with delay ring buffers (equivalence with the source kernel sums: tests/test_kernels.py);
  * nested lax.scan: outer loop = 1 ms output sample, inner loop = 1/dt Euler steps.
    Only per-ms outputs leave the GPU: population spike counts, the LFP proxy (summed STN synaptic
    current, anti-alias low-pass filtered at the integration rate, sampled at the end of each ms) and, optionally, per-neuron spike counts (validation only);
  * chunked: run(state, ...) returns the state, so DBS amplitude can change between chunks
    (Phase 1 forward check, Phase 5 environment).

Cohort parameters (one scalar each, per instance): see PARAM_NAMES. Defaults reproduce the source.
"""
from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import neurons as nj

F32 = jnp.float32
POPS = ("th", "stn", "gpe", "gpi", "d2", "d1", "rs", "fsi")
DEFAULT_PARAMS = dict(pd=0.0, g_stn_gpe=1.0, g_gpe_stn=1.0, g_gpe_gpe=1.0, g_str_gpe=1.0,
                      g_ctx_stn=1.0, g_gpi_th=1.0, I_stn_bias=0.0, I_gpe_app=3.0, noise_sd=0.0)
PARAM_NAMES = tuple(DEFAULT_PARAMS)

# kernel name -> (source population, config synapse key)
KERNEL_MAP = {"S7": ("th", "th_to_rs"), "S2a": ("stn", "stn_to_gpe_ampa"), "S2an": ("stn", "stn_to_gpe_nmda"),
              "S2b": ("stn", "stn_to_gpi"), "S3a": ("gpe", "gpe_to_stn"), "S3b": ("gpe", "gpe_to_gpi"),
              "S3c": ("gpe", "gpe_to_gpe"), "S4": ("gpi", "gpi_to_th"), "S5": ("d2", "d2_to_gpe"),
              "S9": ("d1", "d1_to_gpi"), "S6a": ("rs", "rs_to_d2"), "S6b": ("rs", "rs_to_stn_ampa"),
              "S6bn": ("rs", "rs_to_stn_nmda")}


def params_array(**overrides) -> np.ndarray:
    p = dict(DEFAULT_PARAMS); p.update(overrides)
    return np.array([p[k] for k in PARAM_NAMES], np.float32)


def kernel_table(cfg: dict, dt: float) -> dict:
    tab = {}
    for name, (src, key) in KERNEL_MAP.items():
        s = cfg["synapses"][key]
        D = int(round(s["td"] / dt))
        if s["kernel"] == "alpha":
            amp = s["gpeak"] / (s["tau"] * math.exp(-1)) * dt
            tab[name] = (src, "alpha", amp, math.exp(-dt / s["tau"]), None, D)
        else:
            td_, tr_ = s["tau_d"], s["tau_r"]
            tp = td_ * tr_ / (td_ - tr_) * math.log(td_ / tr_)
            f = 1.0 / (math.exp(-tp / td_) - math.exp(-tp / tr_))
            tab[name] = (src, "biexp", s["gpeak"] * f, math.exp(-dt / td_), math.exp(-dt / tr_), D)
    return tab


@functools.lru_cache(maxsize=4)
def _build(cfg_path: str, dt: float):
    cfg = nj.load_config(cfg_path)
    P = {k: {kk: F32(v) for kk, v in nj.cell_params(cfg, k).items()} for k in nj.CELL_TYPES}
    KT = kernel_table(cfg, dt)
    RING = max(D for *_, D in KT.values()) + 2          # delay ring length in steps (depends on dt)
    syn = cfg["synapses"]
    E = {k: float(v["E"]) for k, v in syn.items() if "E" in v}
    tau_i = float(cfg["populations"]["str"]["gaba_gate"]["tau_i"])
    alpha_c = syn["rs_to_fsi"]["gpeak"] / (syn["rs_to_fsi"]["tau"] * math.exp(-1))
    tau_c = float(syn["rs_to_fsi"]["tau"])
    pw = int(round(cfg["dbs"]["pulse_width_ms"] / dt))
    per_ms = int(round(1.0 / dt))
    DTF = F32(dt)
    sq_dt = F32(math.sqrt(dt))
    aa = cfg["recording"]["anti_alias"]
    lp_a = F32(1.0 - math.exp(-dt * 2 * math.pi * aa["fc_hz"] / 1000.0))   # per-stage coefficient
    n_lp = int(aa["n_stages"])
    V_ref = F32(cfg["recording"]["driving_force_V_ref_mV"])        # fixed driving force for the LFP proxy

    def init_state(inst, prm):
        st = {
            "th": nj.init_cell("th", inst["V0_th"], P["th"]), "stn": nj.init_cell("stn", inst["V0_stn"], P["stn"]),
            "gpe": nj.init_cell("gpe", inst["V0_gpe"], P["gpe"]), "gpi": nj.init_cell("gpi", inst["V0_gpi"], P["gpi"]),
            "d2": nj.init_cell("str_d2", inst["V0_d2"], P["str_d2"]), "d1": nj.init_cell("str_d1", inst["V0_d1"], P["str_d1"]),
            "rs": nj.init_cell("ctx_rs", jnp.zeros(10, F32), P["ctx_rs"]),
            "fsi": nj.init_cell("ctx_fsi", jnp.zeros(10, F32), P["ctx_fsi"]),
            "K": {n: (jnp.zeros(10, F32), jnp.zeros(10, F32)) for n in KT},
            "ring": {p: jnp.zeros((RING, 10), F32) for p in ("th", "stn", "gpe", "gpi", "d2", "d1", "rs")},
            "S1a": jnp.zeros(10, F32), "Z1a": jnp.zeros(10, F32), "S1b": jnp.zeros(10, F32),
            "Z1b": jnp.zeros(10, F32), "S1c": jnp.zeros(10, F32), "S8": jnp.zeros(10, F32),
            "k": jnp.zeros((), jnp.int32),
            "lp": jnp.zeros(n_lp, F32),
        }
        return st

    def S_of(st):
        out = {}
        for n, (src, kind, amp, q1, q2, D) in KT.items():
            A, B = st["K"][n]
            out[n] = amp * B if kind == "alpha" else amp * (A - B)
        return out

    def step(st, inst, prm, dbs_amp, period, xi):
        pr = dict(zip(PARAM_NAMES, prm))
        pd = pr["pd"]
        S = S_of(st)
        roll = lambda x, k: jnp.roll(x, -k)              # y[j] = x[j+k]
        perm = inst["perm"]
        take = lambda x, j: x[perm[j]]
        V = {c: st[c]["V"] for c in POPS}

        # synaptic currents (source names)
        Igith = 0.112 * pr["g_gpi_th"] * (V["th"] - E["gpi_to_th"]) * S["S4"]
        Igesn = 0.5 * pr["g_gpe_stn"] * (V["stn"] - E["gpe_to_stn"]) * (S["S3a"] + roll(S["S3a"], 1))
        Icsa = inst["gcorsna"] * pr["g_ctx_stn"] * (V["stn"] - E["rs_to_stn_ampa"]) * (S["S6b"] + roll(S["S6b"], 1))
        Icsn = inst["gcorsnn"] * pr["g_ctx_stn"] * (V["stn"] - E["rs_to_stn_nmda"]) * (S["S6bn"] + roll(S["S6bn"], 1))
        Isga = inst["gsngea"] * pr["g_stn_gpe"] * (V["gpe"] - E["stn_to_gpe_ampa"]) * (S["S2a"] + roll(S["S2a"], -1))
        Isgn = inst["gsngen"] * pr["g_stn_gpe"] * (V["gpe"] - E["stn_to_gpe_nmda"]) * (S["S2an"] + roll(S["S2an"], -1))
        Igege = 0.25 * (3 * pd + 1) * pr["g_gpe_gpe"] * inst["ggege"] * (V["gpe"] - E["gpe_to_gpe"]) * (roll(S["S3c"], 1) + roll(S["S3c"], -2))
        Istrgpe = 0.5 * pr["g_str_gpe"] * (V["gpe"] - E["d2_to_gpe"]) * jnp.sum(S["S5"])
        Isngi = inst["gsngi"] * (V["gpi"] - E["stn_to_gpi"]) * (S["S2b"] + roll(S["S2b"], -1))
        Igigi = 0.5 * (V["gpi"] - E["gpe_to_gpi"]) * (roll(S["S3b"], 1) + roll(S["S3b"], -2))
        Istrgpi = 0.5 * (V["gpi"] - E["d1_to_gpi"]) * jnp.sum(S["S9"])
        Sd2 = sum(take(st["S1c"], j) for j in range(4)); Sd1 = sum(take(st["S8"], j) for j in range(12, 15))
        Sfsi = sum(take(st["S1b"], j) for j in range(4, 8)); Srs = sum(take(st["S1a"], j) for j in range(8, 12))
        Igaba5 = (0.1 / 4) * (V["d2"] - E["d2_to_d2"]) * Sd2
        Icorstr5 = 0.07 * (V["d2"] - E["rs_to_d2"]) * S["S6a"]
        Igaba6 = (0.1 / 3) * (V["d1"] - E["d1_to_d1"]) * Sd1
        Icorstr6 = (0.07 - 0.044 * pd + inst["gcordrstr_jitter"]) * (V["d1"] - E["rs_to_d1"]) * S["S6a"]
        Iie = 0.2 * (V["rs"] - E["fsi_to_rs"]) * Sfsi
        Ithcor = 0.15 * (V["rs"] - E["th_to_rs"]) * S["S7"]
        Iei = 0.1 * (V["fsi"] - E["rs_to_fsi"]) * Srs

        k = st["k"] + 1
        Idbs = jnp.where((period > 0) & (k % jnp.maximum(period, 1) < pw), dbs_amp, F32(0.0))
        nz = pr["noise_sd"] / sq_dt * xi                 # Euler-Maruyama: dV += noise_sd*sqrt(dt)*N(0,1)

        pstr = dict(P["str_d2"]); pstr["gm_eff"] = (2.6 - 1.1 * pd) * P["str_d2"]["gm"]
        pgpe = dict(P["gpe"]); pgpe["Iapp"] = pr["I_gpe_app"]
        new = {}
        new["th"], _ = nj.step_cell("th", st["th"], -Igith + nz[0], P["th"], DTF)
        new["stn"], _ = nj.step_cell("stn", st["stn"], -(Igesn + Icsa + Icsn) + Idbs + pr["I_stn_bias"] + nz[1], P["stn"], DTF)
        new["gpe"], _ = nj.step_cell("gpe", st["gpe"], -(Isga + Isgn + Igege + Istrgpe) + nz[2], pgpe, DTF)
        new["gpi"], _ = nj.step_cell("gpi", st["gpi"], -(Isngi + Igigi + Istrgpi) + nz[3], P["gpi"], DTF)
        new["d2"], _ = nj.step_cell("str_d2", st["d2"], -(Igaba5 + Icorstr5) + nz[4], pstr, DTF)
        new["d1"], _ = nj.step_cell("str_d1", st["d1"], -(Igaba6 + Icorstr6) + nz[5], pstr, DTF)
        new["rs"], rs_fire = nj.step_cell("ctx_rs", st["rs"], -(Iie + Ithcor), P["ctx_rs"], DTF)
        new["fsi"], _ = nj.step_cell("ctx_fsi", st["fsi"], -Iei, P["ctx_fsi"], DTF)

        S1c = st["S1c"] + DTF * (2 * (1 + jnp.tanh(V["d2"] / 4)) * (1 - st["S1c"]) - st["S1c"] / tau_i)
        S8 = st["S8"] + DTF * (2 * (1 + jnp.tanh(V["d1"] / 4)) * (1 - st["S8"]) - st["S8"] / tau_i)
        uce = jnp.where((V["rs"] < -10) & (new["rs"]["V"] > -10), F32(alpha_c / dt), F32(0.0))
        S1a = st["S1a"] + DTF * st["Z1a"]
        Z1a = st["Z1a"] + DTF * (uce - 2 / tau_c * st["Z1a"] - S1a / tau_c ** 2)
        uci = jnp.where((V["fsi"] < -10) & (new["fsi"]["V"] > -10), F32(alpha_c / dt), F32(0.0))
        S1b = st["S1b"] + DTF * st["Z1b"]
        Z1b = st["Z1b"] + DTF * (uci - 2 / tau_c * st["Z1b"] - S1b / tau_c ** 2)

        up10 = lambda c: ((V[c] < -10) & (new[c]["V"] > -10)).astype(F32)
        flags = {c: up10(c) for c in ("th", "stn", "gpe", "gpi", "d2", "d1")}
        flags["rs"] = rs_fire.astype(F32)
        ring = {p: st["ring"][p].at[k % RING].set(flags[p]) for p in flags}
        K = {}
        for n, (src, kind, amp, q1, q2, D) in KT.items():
            A, B = st["K"][n]
            starts = jnp.where(k - D >= 1, ring[src][(k - D) % RING], F32(0.0))
            if kind == "alpha":
                K[n] = (q1 * A + starts, q1 * (B + A))
            else:
                K[n] = (q1 * A + starts, q2 * B + starts)
        rec = jnp.stack([(V[c] <= -20) & (new[c]["V"] > -20) for c in POPS])          # (8, 10)
        # LFP proxy: synaptic input currents to STN with the driving force fixed at V_ref, so the proxy
        # tracks synaptic activity and not the intracellular DBS depolarisation (CHANGE_LOG 1.3-E2)
        Vr = jnp.full(10, V_ref)
        x = jnp.sum(0.5 * pr["g_gpe_stn"] * (Vr - E["gpe_to_stn"]) * (S["S3a"] + roll(S["S3a"], 1))
                    + inst["gcorsna"] * pr["g_ctx_stn"] * (Vr - E["rs_to_stn_ampa"]) * (S["S6b"] + roll(S["S6b"], 1))
                    + inst["gcorsnn"] * pr["g_ctx_stn"] * (Vr - E["rs_to_stn_nmda"]) * (S["S6bn"] + roll(S["S6bn"], 1)))
        lp = st["lp"]; stages = []
        for i in range(n_lp):                          # anti-alias low-pass before 1 kHz sampling
            x = lp[i] + lp_a * (x - lp[i]); stages.append(x)
        new.update(K=K, ring=ring, S1a=S1a, Z1a=Z1a, S1b=S1b, Z1b=Z1b, S1c=S1c, S8=S8, k=k,
                   lp=jnp.stack(stages))
        return new, rec, x

    def run_one(st, inst, prm, dbs_amp, period, key, n_ms, record_neurons, noise):
        def one_ms(carry, key_ms):
            st = carry
            xis = (jax.random.normal(key_ms, (per_ms, 6, 10), F32) if noise
                   else jnp.zeros((per_ms, 6, 10), F32))

            def body(c, xi):
                st, acc, lf = c
                st, rec, lfp = step(st, inst, prm, dbs_amp, period, xi)
                return (st, acc + rec.astype(jnp.int32), lfp), None

            (st, acc, lf), _ = jax.lax.scan(body, (st, jnp.zeros((8, 10), jnp.int32), F32(0.0)), xis)
            out = (acc.sum(1), lf, acc.astype(jnp.int8) if record_neurons else None)   # sample at ms end
            return st, out

        keys = jax.random.split(key, n_ms)
        st, (counts, lfp, neur) = jax.lax.scan(one_ms, st, keys)
        return st, counts, lfp, neur

    v_init = jax.jit(jax.vmap(init_state))
    v_run = jax.jit(jax.vmap(run_one, in_axes=(0, 0, 0, 0, 0, 0, None, None, None)),
                    static_argnums=(6, 7, 8))
    return v_init, v_run, per_ms


class Network:
    """Batched simulator. inst: stacked instance arrays (structure.stack_instances); params: (B, 10)."""

    def __init__(self, cfg_path=None, dt: float = 0.01):
        self.cfg_path = str(cfg_path or (nj.ROOT / "configs/phase1_sim.yaml"))
        self.dt = dt
        self._init, self._run, self.per_ms = _build(self.cfg_path, dt)

    def init(self, inst: dict, params: np.ndarray):
        inst_j = {k: jnp.asarray(v, jnp.int32 if k == "perm" else F32) for k, v in inst.items()}
        return self._init(inst_j, jnp.asarray(params, F32)), inst_j

    def run(self, state, inst_j, params, n_ms: int, key, dbs_amp=0.0, dbs_freq=0.0,
            record_neurons: bool = False, noise: bool = False):
        B = params.shape[0]
        amp = jnp.broadcast_to(jnp.asarray(dbs_amp, F32), (B,))
        freq = np.broadcast_to(np.asarray(dbs_freq, np.float64), (B,))
        period = jnp.asarray(np.where(freq > 0, np.round(1000.0 / np.maximum(freq, 1e-9) / self.dt), 0), jnp.int32)
        keys = jax.random.split(key, B)
        return self._run(state, inst_j, jnp.asarray(params, F32), amp, period, keys,
                         int(n_ms), bool(record_neurons), bool(noise))
