"""Phase 7 gate: writes results/phase7/GATE_REPORT.md (frozen at the lock). Plan gate: every evaluation complete;
statistics computed by the pre-registered plan only; verdicts for H1-H4 recorded, whatever they are (+ forward checks).
Hypothesis verdicts are results, not gate items: a hypothesis that does not hold does not block the gate."""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase7/metrics"
J = lambda f: json.loads((M / f).read_text())
tr, te, rb, ab, sb, st, fw = J("post_rand_test_training.json"), J("test_eval.json"), J("robustness_H4.json"), J("ablations.json"), \
    J("sobol_H3.json"), J("statistics.json"), J("forward_checks.json")
S = te["summary"]; H2 = st["H2"]; V = st["verdicts"]
steps = [
 ("7.0 posterior-randomised RL for every test patient (recordings only; seal unchanged)", tr["PASS"],
  f"{3 * tr['patients'] - len(tr['missing_final'])} policies, {tr['hours']:.1f} h, seal unchanged {tr['seal_unchanged_after']}"),
 ("7.1 unseal; all 8 controllers on 150 test patients x 20 episodes; H1 on test", te["PASS"],
  f"{te['episodes']:,} episodes; post_cond {S['post_cond']['mean_return']:.1f}, continuous {S['continuous']['mean_return']:.1f}"),
 ("7.2 robustness (H4): mean-field fits, all controllers, drop per controller", rb["PASS"],
  f"{rb['fits_usable']}/150 usable fits ({len(rb['fit_failures'])} failures listed)"),
 ("7.3 ablations on all test patients with frozen policies", ab["PASS"], f"{len(ab['ablations'])} simulated + lambda {ab['lambda']}"),
 ("7.4 Sobol indices with CIs for every parameter; map drawn", sb["PASS"], f"N {sb['N']}, {sb['sets']} sets"),
 ("7.5 statistics as pre-registered: verdict, p, effect size, CI for every hypothesis", st["PASS"], "statistics_all.csv"),
 ("Forward F1: every planned table present and complete", fw["F1"]["PASS"], ""),
 ("Forward F2: scalar Results numbers in tables/phase7_summary_numbers.csv", fw["F2"]["PASS"], f"{fw['F2']['numbers']} numbers"),
 ("Forward F3: sealed files unchanged since unsealing", fw["F3"]["PASS"], f"{fw['F3']['files']} files")]
gate = {"every evaluation complete": all(x[1] for x in steps[:5]),
        "statistics computed by the pre-registered plan only": st["PASS"],
        "verdicts for H1-H4 recorded": all(k in V for k in ("H1", "H2", "H3", "H4")), "forward checks": fw["PASS"]}
ok = all(gate.values())
L = ["# Phase 7 gate report: locked test-set evaluation", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.", "",
     "| Step | Result | Measured |", "|---|---|---|"] + [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in steps]
L += ["", "## Hypothesis verdicts (pre-registered; reported whatever they are)", "", "| Hypothesis | Verdict |", "|---|---|"]
L += [f"| {h} | {'HOLDS' if v else 'DOES NOT HOLD'} |" for h, v in V.items()]
L += ["", "## H2 comparisons (posterior-conditioned minus each; Holm over 7)", "",
      "| vs | Median [95% CI] | Holm p | r | Better | Verdict |", "|---|---|---|---|---|---|"]
L += [f"| {c} | {r['median_difference']:+.2f} [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] | {r['p_holm']:.1e} | "
      f"{r['effect_rank_biserial']:+.2f} | {r['patients_post_cond_better']}/{r['n']} | {r['verdict']} |" for c, r in H2.items()]
L += ["", "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"] + [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS' if ok else 'FAIL'}**", "", "Deviations and findings on record: results/CHANGE_LOG.md (Phase 7 entries)."]
(R / "results/phase7/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in steps:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for h, v in V.items():
    print(f"VERDICT {h}: {'HOLDS' if v else 'DOES NOT HOLD'}")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else 'FAIL'}  {k}")
print("PHASE 7 GATE PASS" if ok else "PHASE 7 GATE FAIL")
sys.exit(0 if ok else 1)
