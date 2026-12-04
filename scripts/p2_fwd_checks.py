"""Phase 2 forward checks (run before the Phase 2 lock).

F1 features on the bank: 1,000 random bank items (rng seed 43) go through the planned Phase 3 feature path:
   device layer (recording.device_recording, the item's device seed) -> six features. Target: 0 missing
   values. Six features (PREREGISTRATION): beta peak power, beta peak frequency, aperiodic exponent, aperiodic
   offset, beta-burst rate, mean beta-burst duration. FOOOF (fooof 1.1.1) 1-100 Hz, fixed aperiodic, <= 4
   peaks. No-peak rule (needed for 0 missing; carried into Phase 3): if FOOOF finds no peak centred in
   13-30 Hz, beta peak power/frequency = maximum of the aperiodic-removed log spectrum in 13-30 Hz and its
   frequency
F2 development vs test from the same population, seal kept: parameters (10, OFF) compared using the test
   AGGREGATES of cohort_summary.csv only (Welch t-test: dev values vs test mean/sd/n); six features of the OFF
   device recordings (test recordings are readable) compared with two-sample KS. Holm over all 16 tests.
   Pass if no Holm-corrected p < 0.01
Output: results/phase2/metrics/forward_checks.json
"""
import csv
import json
import pathlib
import sys

import numpy as np
import yaml
import zarr
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
FEATS = ["beta_peak_power", "beta_peak_freq", "aperiodic_exponent", "aperiodic_offset", "burst_rate_hz",
         "burst_mean_dur_ms"]
dev_cfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]


def six(x):
    from fooof import FOOOF
    f, P = q.welch_psd(x)
    fm = FOOOF(max_n_peaks=4, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (1, 100))
    off, expo = fm.aperiodic_params_
    pk = fm.peak_params_
    inb = pk[(pk[:, 0] >= 13) & (pk[:, 0] <= 30)] if pk.size else np.zeros((0, 3))
    if len(inb):
        bf, bp = inb[np.argmax(inb[:, 1])][:2]
    else:                                       # no-peak rule
        m = (fm.freqs >= 13) & (fm.freqs <= 30)
        flat = fm.power_spectrum - (off - np.log10(fm.freqs ** expo))
        k = np.argmax(flat[m]); bf, bp = fm.freqs[m][k], flat[m][k]
    bb = q.beta_bursts(x)
    return [float(bp), float(bf), float(expo), float(off), bb["burst_rate_hz"], bb["burst_mean_dur_ms"]], bool(len(inb))


# ---------------- F1
g = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
N = g["theta"].shape[0]
idx = np.sort(np.random.default_rng(43).choice(N, size=min(1000, N), replace=False))
lfp = g["lfp"].get_orthogonal_selection((idx, slice(None)))
dseed = g["device_seed"].get_orthogonal_selection(idx); valid = g["valid"].get_orthogonal_selection(idx)
F, haspk = [], []
for x, s in zip(lfp, dseed):
    v, h = six(rec.device_recording(x, dev_cfg, np.random.default_rng(int(s)))); F.append(v); haspk.append(h)
F = np.array(F, float)
missing = int((~np.isfinite(F)).sum())
f1 = {"n_items": int(len(idx)), "n_valid_items": int(valid.sum()), "missing_values": missing,
      "missing_by_feature": dict(zip(FEATS, (~np.isfinite(F)).sum(0).tolist())),
      "share_with_fooof_beta_peak": float(np.mean(haspk)), "no_peak_rule_used": int(len(haspk) - sum(haspk)),
      "feature_median": dict(zip(FEATS, np.nanmedian(F, 0).round(4).tolist())), "PASS": missing == 0}
print(f"F1 bank features: {len(idx)} items, missing {missing}, spectral beta peak in {np.mean(haspk):.2f} "
      f"(no-peak rule {f1['no_peak_rule_used']})  {'PASS' if f1['PASS'] else 'FAIL'}")

# ---------------- F2
dev = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
tst = np.load(R / "data/p2_cohort/test_SEALED/recordings/recordings_test.npz")
names = [str(n) for n in dev["param_names"]]
agg = {r["statistic"]: r for r in csv.DictReader((R / "results/phase2/tables/cohort_summary.csv").read_text().splitlines()) if r["section"] == "test"}
n_t = len(tst["patient_id"])
tests = []
for j, n in enumerate(names):
    xd = dev["theta_off"][:, j]; md, sd, nd = xd.mean(), xd.std(ddof=1), len(xd)
    mt, st = float(agg["mean"][n]), float(agg["sd"][n]) * np.sqrt(n_t / (n_t - 1))
    se = np.sqrt(sd ** 2 / nd + st ** 2 / n_t)
    t = (md - mt) / se
    dfw = se ** 4 / ((sd ** 2 / nd) ** 2 / (nd - 1) + (st ** 2 / n_t) ** 2 / (n_t - 1))
    tests.append({"test": f"param:{n}", "kind": "Welch t (test aggregates)", "stat": float(t),
                  "p": float(2 * stats.t.sf(abs(t), dfw))})
Fd = np.array([six(x)[0] for x in dev["rec_off"]]); Ft = np.array([six(x)[0] for x in tst["rec_off"]])
for k, n in enumerate(FEATS):
    ks = stats.ks_2samp(Fd[:, k], Ft[:, k])
    tests.append({"test": f"feature:{n}", "kind": "KS two-sample (OFF recordings)", "stat": float(ks.statistic),
                  "p": float(ks.pvalue)})
order = np.argsort([t["p"] for t in tests]); m = len(tests); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * tests[i]["p"]))
    tests[i]["p_holm"] = run
f2 = {"n_dev": int(len(dev["patient_id"])), "n_test": int(n_t), "tests": tests,
      "min_p_holm": float(min(t["p_holm"] for t in tests)),
      "PASS": all(t["p_holm"] >= 0.01 for t in tests)}
for t in tests:
    print(f"  {t['test']:28s} p {t['p']:.3f}  Holm {t['p_holm']:.3f}")
print(f"F2 dev vs test (16 tests, Holm): min corrected p {f2['min_p_holm']:.3f}  {'PASS' if f2['PASS'] else 'FAIL'}")
PASS = f1["PASS"] and f2["PASS"]
pv.write_json(R / "results/phase2/metrics/forward_checks.json",
              {"F1_bank_features": f1, "F2_dev_vs_test": f2, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=43, params={},
                                                  require_clean=not DEV)})
print("PHASE 2 FORWARD CHECKS PASS" if PASS else "PHASE 2 FORWARD CHECKS FAIL")
