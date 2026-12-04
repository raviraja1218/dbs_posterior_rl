"""Phase 2 prior and patient population distribution (configs/phase2_prior.yaml).

Parameter order = dbsrl.simulator.network.PARAM_NAMES. Used by the pilot (2.2), cohort (2.3),
bank (2.4) and, later, as the NPE prior (Phase 3).
"""
from __future__ import annotations

import pathlib

import numpy as np
import yaml

from ..simulator.network import PARAM_NAMES

ROOT = pathlib.Path(__file__).resolve().parents[3]
CFG = ROOT / "configs/phase2_prior.yaml"


class Prior:
    def __init__(self, path: str | pathlib.Path = CFG):
        self.cfg = yaml.safe_load(pathlib.Path(path).read_text())
        p = self.cfg["prior"]
        self.names = tuple(p)
        if self.names != PARAM_NAMES:
            raise ValueError(f"prior order {self.names} != simulator PARAM_NAMES {PARAM_NAMES}")
        self.lo = np.array([float(p[k]["low"]) for k in self.names])
        self.hi = np.array([float(p[k]["high"]) for k in self.names])
        self.is_log = np.array([p[k]["dist"] == "loguniform" for k in self.names])
        self.pop = self.cfg["population"]

    # ---- transforms between parameter space and the unit cube
    def from_unit(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float)
        lin = self.lo + u * (self.hi - self.lo)
        lg = np.exp(np.log(self.lo, where=self.is_log, out=np.ones_like(self.lo))
                    + u * (np.log(self.hi, where=self.is_log, out=np.ones_like(self.hi))
                           - np.log(self.lo, where=self.is_log, out=np.ones_like(self.lo))))
        return np.where(self.is_log, lg, lin)

    def to_unit(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        safe_lo = np.where(self.is_log, self.lo, 1.0); safe_hi = np.where(self.is_log, self.hi, 2.0)
        safe_x = np.where(self.is_log, np.clip(x, 1e-12, None), 1.0)
        lg = (np.log(safe_x) - np.log(safe_lo)) / (np.log(safe_hi) - np.log(safe_lo))
        return np.where(self.is_log, lg, (x - self.lo) / (self.hi - self.lo))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.from_unit(rng.random((n, len(self.names))))

    def in_support(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return np.all((x >= self.lo - 1e-12) & (x <= self.hi + 1e-12), axis=1)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        ratio = np.where(self.is_log, self.hi, 2.0) / np.where(self.is_log, self.lo, 1.0)
        width = np.where(self.is_log, np.log(ratio), self.hi - self.lo)
        lp = -np.log(width) - np.where(self.is_log, np.log(np.clip(x, 1e-12, None)), 0.0)
        return np.where(self.in_support(x), lp.sum(1), -np.inf)

    # ---- patient population (inside the prior)
    def _trunc(self, rng, draw, lo, hi, n):
        out = draw(n)
        bad = (out < lo) | (out > hi)
        while bad.any():
            out[bad] = draw(int(bad.sum()))
            bad = (out < lo) | (out > hi)
        return out

    def sample_population(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Returns (off, on) parameter arrays (n, 10). ON = same patient with pd_on = pd_off * factor."""
        P, ix = self.pop, {k: i for i, k in enumerate(self.names)}
        off = np.zeros((n, len(self.names)))
        off[:, ix["pd"]] = rng.uniform(P["pd_off"]["low"], P["pd_off"]["high"], n)
        for k in self.names:
            if k.startswith("g_"):
                off[:, ix[k]] = self._trunc(rng, lambda m: np.exp(rng.normal(0.0, P["gains_log_sd"], m)),
                                            self.lo[ix[k]], self.hi[ix[k]], n)
        for k in ("I_stn_bias", "I_gpe_app"):
            d = P[k]
            off[:, ix[k]] = self._trunc(rng, lambda m, d=d: rng.normal(d["mean"], d["sd"], m),
                                        self.lo[ix[k]], self.hi[ix[k]], n)
        off[:, ix["noise_sd"]] = rng.uniform(P["noise_sd"]["low"], P["noise_sd"]["high"], n)
        on = off.copy()
        on[:, ix["pd"]] = off[:, ix["pd"]] * rng.uniform(P["on_pd_factor"]["low"], P["on_pd_factor"]["high"], n)
        return off, on
