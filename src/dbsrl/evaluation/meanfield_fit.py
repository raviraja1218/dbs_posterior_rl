"""Robust fit of the mean-field STN-GPe model to the six recording features of one target.

Used by the Phase 1 forward check F3 and by Phase 7 step 7.2 (robustness test, H4).

Method (CHANGE_LOG 1.5-F3, second fix):
  * free parameters z (11): pd, 5 weight scales (log), cortical noise SD, output scale (log),
    noise tau (log), tau_S and tau_G scales (log);
  * each candidate is scored on K independent noise realisations (default 3 x 20 s): score = mean
    over realisations of the sum of squared normalised errors. Parameter sets near a bifurcation,
    whose features change between noise draws, score badly. This is the failure seen with
    single-draw scoring;
  * cross-entropy search (NC candidates, 10 % elite, R rounds);
  * the 5 best candidates are re-evaluated on 5 fresh noise realisations; the reported error of a
    candidate is the median over those 5 of its max-normalised error; the lowest wins.
Normalised error: |peak freq difference| / 3 Hz; |relative difference| / 0.25 for the other features.
"""
from __future__ import annotations

import jax
import numpy as np

from . import quicklook as q

FEATS = ("beta_peak_power", "beta_peak_freq", "aperiodic_exponent", "aperiodic_offset",
         "burst_rate_hz", "burst_mean_dur_ms")
LO = np.array([0.0] + [np.log(0.25)] * 5 + [0.2, np.log(0.003), np.log(0.5), np.log(0.5), np.log(0.5)])
HI = np.array([1.0] + [np.log(4.0)] * 5 + [12.0, np.log(3.0), np.log(50.0), np.log(2.0), np.log(2.0)])
BURN_MS = 1000


def decode(mf, Z: np.ndarray):
    P = mf.params(len(Z))
    P[:, 0] = np.clip(Z[:, 0], 0, 1); P[:, 1:6] = np.exp(Z[:, 1:6]); P[:, 6] = np.clip(Z[:, 6], 0.05, None)
    P[:, 8] = np.exp(Z[:, 8]); P[:, 9] = np.exp(Z[:, 9]); P[:, 10] = np.exp(Z[:, 10])
    return P, np.exp(Z[:, 7])


def features(mf, Z: np.ndarray, key, T_ms: int) -> list[dict]:
    P, scale = decode(mf, Z)
    _, lfp, _, _ = mf.run(P, T_ms, key)
    return [_safe_features(x * s) for x, s in zip(lfp[:, BURN_MS:], scale)]


def norm_err(fm: dict, ft: dict):
    if fm["beta_peak_freq"] is None or ft["beta_peak_freq"] is None or not np.isfinite(fm["aperiodic_exponent"]):
        return None
    return [abs(fm["beta_peak_freq"] - ft["beta_peak_freq"]) / 3.0] + \
           [abs(fm[k] - ft[k]) / max(abs(ft[k]), 1e-9) / 0.25 for k in FEATS if k != "beta_peak_freq"]


def fit(mf, target: dict, seed: int, NC: int = 256, R: int = 10, K: int = 3, T_ms: int = 20000,
        n_final: int = 5, n_fresh: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    mu, sd = (LO + HI) / 2, (HI - LO) / 2
    pool = []                                                  # (score, z) of every round's elite
    for r in range(R):
        Z = np.clip(rng.normal(mu, sd, (NC, LO.size)), LO, HI)
        S = np.zeros(NC)
        for k in range(K):
            E = [norm_err(f, target) for f in features(mf, Z, jax.random.PRNGKey(seed * 1000 + r * 10 + k), T_ms)]
            S += np.array([np.sum(np.square(e)) if e is not None else 1e6 for e in E]) / K
        el = np.argsort(S)[:max(2, NC // 10)]
        mu, sd = Z[el].mean(0), Z[el].std(0) + 1e-3
        pool += [(S[i], Z[i]) for i in el[:n_final]]
    pool.sort(key=lambda t: t[0])
    finals = np.stack([z for _, z in pool[:n_final]])
    errs = np.full((n_final, n_fresh), np.inf)
    last = [None] * n_final
    for j in range(n_fresh):
        fs = features(mf, finals, jax.random.PRNGKey(seed * 1000 + 900 + j), T_ms)
        for i, f in enumerate(fs):
            e = norm_err(f, target)
            if e is not None:
                errs[i, j] = max(e)
            last[i] = f
    med = np.median(errs, axis=1)
    b = int(np.argmin(med))
    return {"max_normalised_error": float(med[b]), "fresh_errors": errs[b].round(3).tolist(),
            "params_z": finals[b].tolist(), "fit_example": {k: last[b][k] for k in FEATS},
            "target": {k: target[k] for k in FEATS}, "fitted": bool(med[b] <= 1.0)}


def baseline(mf, target: dict, seed: int, T_ms: int = 20000, n_fresh: int = 5) -> dict:
    """Unfitted reference: Holgado's PD parameters (pd = 1, all scales 1, default noise), with only the
    output scale chosen (units differ between the two models), scored like fit()."""
    z0 = np.array([1.0] + [0.0] * 5 + [mf.cfg["project"]["ctx_noise_sd"], 0.0,
                   np.log(mf.cfg["project"]["ctx_ou_tau_ms"]), 0.0, 0.0])
    Z = np.tile(z0, (24, 1)); Z[:, 7] = np.linspace(np.log(0.003), np.log(3.0), 24)
    E = [norm_err(f, target) for f in features(mf, Z, jax.random.PRNGKey(seed * 1000 + 800), T_ms)]
    S = [np.sum(np.square(e)) if e is not None else np.inf for e in E]
    zb = Z[int(np.argmin(S))][None]
    errs = []
    for j in range(n_fresh):
        e = norm_err(features(mf, zb, jax.random.PRNGKey(seed * 1000 + 900 + j), T_ms)[0], target)
        errs.append(max(e) if e is not None else np.inf)
    return {"max_normalised_error": float(np.median(errs)), "fresh_errors": np.round(errs, 3).tolist()}


# ------------------------------------------------------------------ model-agnostic version
class Spec:
    """Adapter: a model, its fit bounds and the mapping from search vector z to model parameters."""

    def __init__(self, name, model, lo, hi, decode_fn, z_base, scale_idx):
        self.name, self.model, self.lo, self.hi = name, model, np.asarray(lo), np.asarray(hi)
        self.decode, self.z_base, self.scale_idx = decode_fn, np.asarray(z_base), scale_idx

    def lfp(self, Z, key, T_ms):
        P = self.decode(Z)
        out = self.model.run(P, T_ms, key)
        return out[1]


def holgado_spec(mf):
    def dec(Z):
        return decode(mf, Z)[0]
    z0 = np.array([1.0] + [0.0] * 5 + [mf.cfg["project"]["ctx_noise_sd"], 0.0,
                   np.log(mf.cfg["project"]["ctx_ou_tau_ms"]), 0.0, 0.0])
    return Spec("holgado2010", mf, LO, HI, dec, z0, 7)


def pavlides_spec(pm):
    from ..simulator.meanfield_pavlides import PV_NAMES
    # z: 8 log scales (6 weights, C, Str), noise SD, log noise tau, log output scale, 2 log tau scales
    lo = np.array([np.log(0.25)] * 6 + [np.log(0.5)] * 2 + [1.0, np.log(0.5), np.log(1e-4), np.log(0.5), np.log(0.5)])
    hi = np.array([np.log(4.0)] * 6 + [np.log(2.0)] * 2 + [60.0, np.log(50.0), np.log(1.0), np.log(2.0), np.log(2.0)])
    idx = {n: i for i, n in enumerate(PV_NAMES)}

    def dec(Z):
        P = pm.params(len(Z))
        for j, n in enumerate(("s_wgs", "s_wsg", "s_wgg", "s_wcs", "s_wsc", "s_wcc", "s_C", "s_Str")):
            P[:, idx[n]] = np.exp(Z[:, j])
        P[:, idx["noise_sd"]] = np.clip(Z[:, 8], 0.1, None); P[:, idx["noise_tau_ms"]] = np.exp(Z[:, 9])
        P[:, idx["s_tau_s"]] = np.exp(Z[:, 11]); P[:, idx["s_tau_g"]] = np.exp(Z[:, 12])
        return P
    z0 = np.array([0.0] * 8 + [10.0, np.log(10.0), 0.0, 0.0, 0.0])
    return Spec("pavlides2015", pm, lo, hi, dec, z0, 10)


BAD = {k: None for k in FEATS} | {"aperiodic_exponent": float("nan")}


def _safe_features(x):
    """Features of one signal; a flat or non-finite signal (degenerate candidate) scores as failed."""
    if not np.isfinite(x).all() or np.std(x) < 1e-9:
        return dict(BAD)
    try:
        return q.six_features(x)
    except Exception:
        return dict(BAD)


def _feats(spec, Z, key, T_ms):
    lfp = spec.lfp(Z, key, T_ms)
    return [_safe_features(x * np.exp(s)) for x, s in zip(lfp[:, BURN_MS:], Z[:, spec.scale_idx])]


def fit_spec(spec, target: dict, seed: int, NC: int = 256, R: int = 10, K: int = 3, T_ms: int = 20000,
             n_final: int = 5, n_fresh: int = 5) -> dict:
    """Robust fit (same procedure as fit()) for any Spec."""
    rng = np.random.default_rng(seed)
    mu, sd = (spec.lo + spec.hi) / 2, (spec.hi - spec.lo) / 2
    pool = []
    for r in range(R):
        Z = np.clip(rng.normal(mu, sd, (NC, spec.lo.size)), spec.lo, spec.hi)
        S = np.zeros(NC)
        for k in range(K):
            E = [norm_err(f, target) for f in _feats(spec, Z, jax.random.PRNGKey(seed * 1000 + r * 10 + k), T_ms)]
            S += np.array([np.sum(np.square(e)) if e is not None else 1e6 for e in E]) / K
        el = np.argsort(S)[:max(2, NC // 10)]
        mu, sd = Z[el].mean(0), Z[el].std(0) + 1e-3
        pool += [(S[i], Z[i]) for i in el[:n_final]]
    pool.sort(key=lambda t: t[0])
    finals = np.stack([z for _, z in pool[:n_final]])
    errs = np.full((n_final, n_fresh), np.inf)
    for j in range(n_fresh):
        for i, f in enumerate(_feats(spec, finals, jax.random.PRNGKey(seed * 1000 + 900 + j), T_ms)):
            e = norm_err(f, target)
            if e is not None:
                errs[i, j] = max(e)
    med = np.median(errs, axis=1); b = int(np.argmin(med))
    return {"model": spec.name, "max_normalised_error": float(med[b]), "fresh_errors": errs[b].round(3).tolist(),
            "params_z": finals[b].tolist(), "fitted": bool(med[b] <= 1.0)}


def baseline_spec(spec, target: dict, seed: int, T_ms: int = 20000, n_fresh: int = 5) -> dict:
    """Unfitted published parameters; only the output scale is chosen (units differ)."""
    Z = np.tile(spec.z_base, (24, 1))
    Z[:, spec.scale_idx] = np.linspace(spec.lo[spec.scale_idx], spec.hi[spec.scale_idx], 24)
    E = [norm_err(f, target) for f in _feats(spec, Z, jax.random.PRNGKey(seed * 1000 + 800), T_ms)]
    S = [np.sum(np.square(e)) if e is not None else np.inf for e in E]
    zb = Z[int(np.argmin(S))][None]
    errs = []
    for j in range(n_fresh):
        e = norm_err(_feats(spec, zb, jax.random.PRNGKey(seed * 1000 + 900 + j), T_ms)[0], target)
        errs.append(max(e) if e is not None else np.inf)
    return {"max_normalised_error": float(np.median(errs)), "fresh_errors": np.round(errs, 3).tolist()}
