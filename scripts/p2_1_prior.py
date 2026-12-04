"""Step 2.1: prior and population distribution -> Table 1 and checks. No simulation is run here.

Target (Execution Plan 2.1): every range justified by a cited source; prior written to config and
committed before any sampling. This script:
  * verifies the Phase 0 and Phase 1 locks;
  * checks the config: order = simulator PARAM_NAMES, every parameter has a justification and a reference;
  * reports isolated-STN rates at I_stn_bias = -2, 0, +2 from the locked step 1.1 reference curves;
  * checks sampling (parameter values only): 100,000 prior draws in support, population (OFF/ON) inside
    the prior, ON has less dopamine loss than OFF;
  * writes results/phase2/tables/prior_table.csv (Table 1) and results/phase2/metrics/prior_check.json.
"""
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.simulator.network import PARAM_NAMES  # noqa: E402

DEV = "--dev" in sys.argv
n0, n1 = pv.verify_locked(0), pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
print(f"locks verified: phase0 {n0} files, phase1 {n1} files")

pr = Prior()
cfg = pr.cfg["prior"]
checks = {"order_matches_simulator": pr.names == PARAM_NAMES,
          "all_justified": all(cfg[k].get("justification") and cfg[k].get("reference") for k in pr.names)}

# isolated STN rate at the I_stn_bias bounds (locked step 1.1 reference curves)
stn = {}
with open(pv.ROOT / "configs/phase1_reference_fI.csv") as f:
    for r in csv.DictReader(f):
        if r["condition"] == "stn" and float(r["I_uA_cm2"]) in (-2.0, 0.0, 2.0):
            stn[float(r["I_uA_cm2"])] = float(r["rate_hz"])
print("isolated STN rate (spikes/s) at I_stn_bias -2 / 0 / +2:", stn.get(-2.0), stn.get(0.0), stn.get(2.0))

rng = np.random.default_rng(21)                      # parameter draws only, for checking
x = pr.sample(100_000, rng)
off, on = pr.sample_population(10_000, rng)
ipd = PARAM_NAMES.index("pd")
checks.update(prior_in_support=bool(pr.in_support(x).all()),
              population_in_prior=bool(pr.in_support(off).all() and pr.in_support(on).all()),
              on_less_dopamine_loss=bool(np.all(on[:, ipd] < off[:, ipd])),
              log_prob_finite=bool(np.isfinite(pr.log_prob(x[:1000])).all()))

TAB = pv.ROOT / "results/phase2/tables"; TAB.mkdir(parents=True, exist_ok=True)
pop = pr.cfg["population"]
pop_txt = {"pd": f"OFF U({pop['pd_off']['low']}, {pop['pd_off']['high']}); ON = OFF x U({pop['on_pd_factor']['low']}, {pop['on_pd_factor']['high']})",
           "I_stn_bias": f"N({pop['I_stn_bias']['mean']}, {pop['I_stn_bias']['sd']}^2) truncated",
           "I_gpe_app": f"N({pop['I_gpe_app']['mean']}, {pop['I_gpe_app']['sd']}^2) truncated",
           "noise_sd": f"U({pop['noise_sd']['low']}, {pop['noise_sd']['high']})"}
with open(TAB / "prior_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["parameter", "meaning", "units", "prior", "low", "high", "source_value", "patient_population",
                "justification", "reference"])
    for k in pr.names:
        c = cfg[k]
        w.writerow([k, c["meaning"], c["units"], c["dist"], c["low"], c["high"], c["source_value"],
                    pop_txt.get(k, f"log-normal(0, {pop['gains_log_sd']}^2) truncated" if k.startswith("g_") else ""),
                    c["justification"], c["reference"]])

summary = {"checks": checks, "PASS": all(checks.values()), "isolated_stn_rate_at_bias": stn,
           "population_summary": {"pd_off_mean": float(off[:, ipd].mean()), "pd_on_mean": float(on[:, ipd].mean())},
           "provenance": pv.provenance_record("configs/phase2_prior.yaml", seed=21, params={},
                                              extra={"prior_sha256": pv.sha256(pv.ROOT / "configs/phase2_prior.yaml")},
                                              require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase2/metrics/prior_check.json", summary)
for k, v in checks.items():
    print(f"{k:26s} {'PASS' if v else 'FAIL'}")
print("STEP 2.1", "PASS" if summary["PASS"] else "FAIL")
