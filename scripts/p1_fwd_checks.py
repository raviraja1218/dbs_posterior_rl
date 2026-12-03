"""Phase 1 forward checks (Execution Plan, Phase 1 gate), definitions in CHANGE_LOG step 1.5.

F1 prior robustness: 100 random parameter sets from configs/phase2_prior_draft.yaml (network seeds
   800-899), 5 s with the noise path on. >= 90 must end with finite outputs and |V| < 200 mV everywhere.
F2 amplitude switching: 5 PD networks (seeds 900-904), 130 Hz DBS, amplitude redrawn U(0, 300) every
   100 ms for 5 s through the chunked interface. All outputs finite and |V| < 200 mV.
F3 mean-field fitting of the H4 model (Pavlides et al. 2015 cortex-BG model; src/dbsrl/evaluation/
   meanfield_fit.py robust fit; CHANGE_LOG "F3 failed three times"):
   targets = six features of 5 spiking PD runs (seeds 910-914).
   F3a the fit completes for all 5 targets with finite errors on every fresh noise realisation;
   F3b for every target the fitted median max-normalised error is <= 0.5 x that of the unfitted
       published Pavlides model (only its output scale matched);
   F3c (descriptive, carried to Phase 7) number of targets within 3 Hz / 25 % (max error <= 1).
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
from dbsrl.evaluation import meanfield_fit as mff  # noqa: E402
prm = np.stack([nw.params_array(pd=1.0)] * 5)
st, ij = net.init(ss.stack_instances(range(910, 915)), prm)
_, _, l, _ = net.run(st, ij, prm, 10000, jax.random.PRNGKey(0))
targets = [q.six_features(x) for x in np.asarray(l)[:, 1000:]]
from dbsrl.simulator.meanfield_pavlides import PavlidesModel  # noqa: E402
spec = mff.pavlides_spec(PavlidesModel())          # H4 "different world" (CHANGE_LOG: F3 failed three times)
fits = []
for ti, t in enumerate(targets):
    t0 = time.time()
    r = mff.fit_spec(spec, t, seed=910 + ti)
    b = mff.baseline_spec(spec, t, seed=910 + ti)
    r["unfitted_max_normalised_error"] = b["max_normalised_error"]
    r["ratio_to_unfitted"] = r["max_normalised_error"] / b["max_normalised_error"]
    r["all_fresh_finite"] = bool(np.isfinite(r["fresh_errors"]).all())
    fits.append(r)
    print(f"F3 target {ti}: fitted {r['max_normalised_error']:.2f} vs unfitted {b['max_normalised_error']:.2f} "
          f"(ratio {r['ratio_to_unfitted']:.2f}; within 25%/3 Hz: {r['fitted']})  {time.time() - t0:.0f} s")
f3a = all(r["all_fresh_finite"] for r in fits)
f3b = all(r["ratio_to_unfitted"] <= 0.5 for r in fits)
out["F3_meanfield_fit"] = {"F3a_fit_completes_finite": f3a, "F3b_halves_unfitted_error": f3b,
                           "F3c_within_tolerance (descriptive)": int(sum(r["fitted"] for r in fits)),
                           "detail": fits, "PASS": bool(f3a and f3b)}

summary = {**out, "PASS": all(v["PASS"] for v in out.values()),
           "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=800, params={},
                                              extra={"device": str(jax.devices()[0])}, require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase1/metrics/forward_checks.json", summary)
for k, v in out.items():
    print(f"{k:24s} {'PASS' if v['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")
