"""Phase 1 forward checks (Execution Plan, Phase 1 gate), definitions in CHANGE_LOG step 1.5.

F1 prior robustness: 100 random parameter sets from configs/phase2_prior_draft.yaml (network seeds
   800-899), 5 s with the noise path on. >= 90 must end with finite outputs and |V| < 200 mV everywhere.
F2 amplitude switching: 5 PD networks (seeds 900-904), 130 Hz DBS, amplitude redrawn U(0, 300) every
   100 ms for 5 s through the chunked interface. All outputs finite and |V| < 200 mV.
F3 mean-field fitting: the mean-field model is fitted (cross-entropy search, 512 candidates x 10 rounds,
   20 s per candidate; free: pd, 5 weight scales, noise SD, noise tau, output scale, tau_S and tau_G
   scales) to the six features of 5 spiking PD runs (seeds 910-914). The best candidate is re-evaluated
   on fresh noise, and that re-evaluation is scored. A target counts as fitted when peak frequency is
   within 3 Hz and the other five features within 25%. >= 3/5 targets fitted (CHANGE_LOG 1.5-F3 fix).
Output: results/phase1/metrics/forward_checks.json
"""
import pathlib
import sys
import time

import jax
import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402
from dbsrl.simulator.meanfield import MeanField  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
net = nw.Network()
out = {}


def bounded(st):
    Vs = [np.asarray(st[p]["V"]) for p in nw.POPS]
    return np.all([np.isfinite(V).all(1) & (np.abs(V) < 200).all(1) for V in Vs], axis=0)


# ------------------------------------------------------------------ F1
prior = yaml.safe_load((pv.ROOT / "configs/phase2_prior_draft.yaml").read_text())["parameters"]
rng = np.random.default_rng(2026)
n = 100
draws = {}
for k, d in prior.items():
    draws[k] = (np.exp(rng.uniform(np.log(d["low"]), np.log(d["high"]), n)) if d["dist"] == "loguniform"
                else rng.uniform(d["low"], d["high"], n))
name = {"dopamine_loss_pd": "pd"}
prm = np.stack([nw.params_array(**{name.get(k, k): float(draws[k][i]) for k in draws}) for i in range(n)])
st, ij = net.init(ss.stack_instances(range(800, 800 + n)), prm)
t0 = time.time()
st, c, l, _ = net.run(st, ij, prm, 5000, jax.random.PRNGKey(1), noise=True)
ok = bounded(st) & np.isfinite(np.asarray(l)).all(1)
rates = np.asarray(c)[:, 1000:].sum(1) / 10 / 4.0
out["F1_prior_robustness"] = {"n_ok": int(ok.sum()), "n": n, "PASS": bool(ok.sum() >= 90), "wall_s": time.time() - t0,
                              "median_rates": dict(zip(nw.POPS, np.round(np.median(rates, 0), 2).tolist()))}
print(f"F1: {ok.sum()}/{n} runs finite and bounded")

# ------------------------------------------------------------------ F2
seeds = list(range(900, 905))
prm = np.stack([nw.params_array(pd=1.0)] * 5)
st, ij = net.init(ss.stack_instances(seeds), prm)
amps, stn, fin = [], [], True
for i in range(50):
    a = rng.uniform(0, 300, 5).astype(np.float32)
    st, c, l, _ = net.run(st, ij, prm, 100, jax.random.PRNGKey(i), dbs_amp=a, dbs_freq=130.0)
    fin &= bool(np.isfinite(np.asarray(l)).all()) and bool(bounded(st).all())
    amps.append(a); stn.append(np.asarray(c)[:, :, nw.POPS.index("stn")].sum(1) / 10 / 0.1)
corr = float(np.corrcoef(np.concatenate(amps), np.concatenate(stn))[0, 1])
out["F2_amplitude_switching"] = {"finite_and_bounded": fin, "corr_amplitude_vs_stn_rate": corr, "PASS": fin}
print(f"F2: finite {fin}, corr(amplitude, STN rate) = {corr:.2f}")

# ------------------------------------------------------------------ F3
FEATS = ["beta_peak_power", "beta_peak_freq", "aperiodic_exponent", "aperiodic_offset", "burst_rate_hz", "burst_mean_dur_ms"]
prm = np.stack([nw.params_array(pd=1.0)] * 5)
st, ij = net.init(ss.stack_instances(range(910, 915)), prm)
_, _, l, _ = net.run(st, ij, prm, 10000, jax.random.PRNGKey(0))
targets = [q.six_features(x) for x in np.asarray(l)[:, 1000:]]
mf = MeanField()
lo = np.array([0.0] + [np.log(0.25)] * 5 + [0.2, np.log(0.003), np.log(0.5), np.log(0.5), np.log(0.5)])
hi = np.array([1.0] + [np.log(4.0)] * 5 + [12.0, np.log(3.0), np.log(50.0), np.log(2.0), np.log(2.0)])
NC, ROUNDS, T_FIT = 512, 10, 20000


def mf_features(Z, key):
    P = mf.params(len(Z)); P[:, 0] = np.clip(Z[:, 0], 0, 1); P[:, 1:6] = np.exp(Z[:, 1:6])
    P[:, 6] = np.clip(Z[:, 6], 0.05, None); P[:, 8] = np.exp(Z[:, 8])
    P[:, 9] = np.exp(Z[:, 9]); P[:, 10] = np.exp(Z[:, 10])
    _, lm, _, _ = mf.run(P, T_FIT, key)
    return [q.six_features(x * s) for x, s in zip(lm[:, 1000:], np.exp(Z[:, 7]))]


def norm_err(fm, ft):
    if fm["beta_peak_freq"] is None or ft["beta_peak_freq"] is None or not np.isfinite(fm["aperiodic_exponent"]):
        return None
    return [abs(fm["beta_peak_freq"] - ft["beta_peak_freq"]) / 3.0] + \
           [abs(fm[k] - ft[k]) / max(abs(ft[k]), 1e-9) / 0.25 for k in FEATS if k != "beta_peak_freq"]


fits = []
for ti, t in enumerate(targets):
    mu, sd, best = (lo + hi) / 2, (hi - lo) / 2, (np.inf, None)
    for r in range(ROUNDS):
        Z = np.clip(rng.normal(mu, sd, (NC, len(lo))), lo, hi)
        fs = mf_features(Z, jax.random.PRNGKey(100 * ti + r))
        E = [norm_err(f, t) for f in fs]
        S = np.array([np.sum(np.square(e)) if e is not None else 1e9 for e in E])
        el = np.argsort(S)[:NC // 10]
        mu, sd = Z[el].mean(0), Z[el].std(0) + 1e-3
        if S[el[0]] < best[0]:
            best = (S[el[0]], Z[el[0]])
    f_re = mf_features(best[1][None], jax.random.PRNGKey(99999 + ti))[0]        # fresh-noise re-evaluation
    e_re = norm_err(f_re, t)
    mx = float(max(e_re)) if e_re is not None else float("inf")
    fits.append({"target": {k: t[k] for k in FEATS}, "fit_reevaluated": {k: f_re[k] for k in FEATS},
                 "params_z": best[1].tolist(), "max_normalised_error": mx, "fitted": bool(mx <= 1.0)})
    print(f"F3 target {ti}: max normalised error {mx:.2f}")
n_fit = sum(f["fitted"] for f in fits)
out["F3_meanfield_fit"] = {"n_fitted": int(n_fit), "detail": fits, "PASS": bool(n_fit >= 3)}

summary = {**out, "PASS": all(v["PASS"] for v in out.values()),
           "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=800, params={},
                                              extra={"device": str(jax.devices()[0])}, require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase1/metrics/forward_checks.json", summary)
for k, v in out.items():
    print(f"{k:24s} {'PASS' if v['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")
