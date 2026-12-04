"""Phase 2 gate: collects every step's result, re-checks the seal and read-only data, writes GATE_REPORT.md."""
import csv
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0); pv.verify_locked(1)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase2/metrics"
J = lambda f: json.loads((M / f).read_text())
rows = list(csv.DictReader((M / "bank_validity_by_stage.csv").read_text().splitlines()))
pilot, cohort, prior, audit, fwd, rev = (J("pilot_validity.json"), J("cohort_validity.json"), J("prior_check.json"),
                                         J("audit.json"), J("forward_checks.json"), J("prior_revision.json"))
seal = {l.split()[1]: l.split()[0] for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines()
        if len(l.split()) == 2 and len(l.split()[0]) == 64}
seal_ok = all((R / k).exists() and pv.sha256(R / k) == v for k, v in seal.items()) and len(seal) == 2
writable = [str(p.relative_to(R)) for d in ("data/p2_pilot_100", "data/p2_cohort", "data/p2_sim_bank")
            for p in [R / d, *(R / d).rglob("*")] if os.stat(p).st_mode & 0o222]
c = pilot["checks"]; k = cohort["checks"]
G = [
 ("2.1 prior: order, justification, support, population inside, ON < OFF (prior v2)", prior["PASS"],
  f"trimmed {', '.join(rev['trimmed'])}; est. invalid {rev['invalid_rate_v1']:.3f} -> {rev['estimated_invalid_rate_v2']:.4f}"),
 ("2.2 C1 no NaN/inf, |V| < 200 mV", c["C1_no_nan"]["PASS"], f"{c['C1_no_nan']['n_finite']}/100"),
 ("2.2 C2 >= 90% physiological", c["C2_physiological"]["PASS"], f"{c['C2_physiological']['fraction']:.2f}"),
 ("2.2 C3 >= 30% beta peak", c["C3_beta_share"]["PASS"], f"{c['C3_beta_share']['fraction']:.2f}"),
 ("2.2 C4 prior predictive coverage >= 0.95 (amended, deviation)", c["C4_prior_predictive"]["PASS"],
  f"PD {c['C4_prior_predictive']['coverage_pd']:.2f}, OFF {c['C4_prior_predictive']['coverage_population_off']:.2f}, "
  f"ON {c['C4_prior_predictive']['coverage_population_on']:.2f}"),
 ("2.3 K1 all 200 patients valid", k["K1_all_valid"]["PASS"], f"{k['K1_all_valid']['n_valid']}/200, redraws {k['K1_all_valid']['redraws']}"),
 ("2.3 K2 >= 30% OFF beta peak", k["K2_beta_share_off"]["PASS"], f"{k['K2_beta_share_off']['fraction']:.3f}"),
 ("2.3 K3 OFF/ON spectra in pilot envelope >= 0.95", k["K3_prior_predictive"]["PASS"],
  f"{k['K3_prior_predictive']['coverage_off']:.2f} / {k['K3_prior_predictive']['coverage_on']:.2f}"),
 ("2.3 split 50 dev / 150 test", cohort["n_dev"] == 50 and cohort["n_test"] == 150, f"{cohort['n_dev']} / {cohort['n_test']}"),
] + [(f"2.4 stage {r['stage']}: |valid - pilot| <= 0.02, size <= 40 GB", r["PASS"] == "True",
      f"valid {r['valid_rate']} vs {r['pilot_valid_rate']} (diff {r['abs_diff_vs_pilot']}), {r['bank_size_GB']} GB")
     for r in rows] + [
 ("2.4 all three stages present", sorted(r["stage"] for r in rows) == ["1", "2", "3"], "1k / 10k / 200k"),
 ("2.5 audit: provenance, seal, seeds, storage", audit["PASS"],
  f"deleted (no provenance): {len(audit['deleted_no_provenance'])}"),
 ("Gate: test truths sealed, checksum unchanged", seal_ok, "SHA-256 vs results/phase2/logs/sealing.txt"),
 ("Gate: dataset folders read-only", not writable, f"{len(writable)} writable paths"),
 ("Forward F1: 1,000 bank items -> device layer -> six features, 0 missing", fwd["F1_bank_features"]["PASS"],
  f"missing {fwd['F1_bank_features']['missing_values']}; no-peak rule used {fwd['F1_bank_features']['no_peak_rule_used']}"),
 ("Forward F2: dev vs test, Holm-corrected p >= 0.01 (16 tests)", fwd["F2_dev_vs_test"]["PASS"],
  f"min corrected p {fwd['F2_dev_vs_test']['min_p_holm']:.3f}"),
]
PASS = all(g[1] for g in G)
L = [f"# Phase 2 gate report: virtual cohort and simulation bank", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. "
     "This file is frozen at the lock and never edited.", "",
     "| Target | Result | Measured |", "|---|---|---|"]
L += [f"| {t} | {'PASS' if p else 'FAIL'} | {v} |" for t, p, v in G]
L += ["", f"**Gate: {'PASS' if PASS else 'FAIL'}**", "", "## Deviations and failures on record (results/CHANGE_LOG.md)", "",
      "1. Step 2.1: `I_stn_bias` corrected from U(-2, 2) to U(-0.25, 0.45) before any sampling (±50% isolated-STN rule).",
      "2. Step 2.2: C4 amended with the author's approval (healthy coverage descriptive; population OFF/ON coverage added) after the first pilot failed C4 (healthy 0.61).",
      "3. Step 2.2: jaxlib segfaults on a second GPU simulation in one process (WSL); every simulation now runs in its own worker process. No effect on results.",
      "4. Step 2.4 stage 1 FAILED with prior v1 (valid 0.935 vs pilot 0.98). Per the Execution Plan the prior was revised (step 2.1b: binomial-test trims of "
      f"{', '.join(rev['trimmed'])}), all prior-v1 Phase 2 data archived unopened in data/superseded_prior_v1 and results/superseded_prior_v1_phase2, and steps 2.1-2.4 re-run on new seeds under unchanged thresholds.",
      f"5. Observation for H1: the ON analogue does not lower LFP beta within patient (median ON/OFF ratio {cohort['descriptive']['beta_power_ratio_on_over_off_median']:.3f}).",
      "6. Phase 3 carry-forward: no-peak rule for beta peak features (forward check F1); NPE trains on bank items with valid = True; invalid items stay in the bank, flagged.",
      "", "## Seal", "", "The 150 test truths (`data/p2_cohort/test_SEALED/`) were never opened. They are opened next in step 7.1."]
(R / "results/phase2/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for t, p, v in G:
    print(f"{'PASS' if p else 'FAIL'}  {t}  [{v}]")
print("PHASE 2 GATE PASS" if PASS else "PHASE 2 GATE FAIL")
sys.exit(0 if PASS else 1)
