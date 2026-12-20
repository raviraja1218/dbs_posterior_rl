"""Phase 8 gate: writes results/phase8/GATE_REPORT.md (frozen at the lock). Plan gate: all five steps done with locked
tools only. Results (PPC above the limit, no medication shift) are findings, not gate items."""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

for ph in range(8):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=True)
R = pv.ROOT; RES = R / "results/phase8"; M = RES / "metrics"
J = lambda f: json.loads((M / f).read_text())
inv, pre, post, ppc, sh, fw = J("inventory_check.json"), J("preprocess.json"), J("real_posteriors.json"), J("real_ppc.json"), \
    J("off_on_shift.json"), J("forward_checks.json")
dl = (RES / "logs/download_log.txt").exists()
steps = [
 ("8.1 download resting-state recordings (ds004998), streamed; source files deleted", dl and fw["F4"]["PASS"],
  f"{fw['F4']['deleted_listed']} recordings; no .zip/.fif/.part left"),
 ("8.2 verify inventory (patients, both states, 2 kHz, LFP channels, rest >= 60 s); checksums", inv["PASS"],
  f"{inv['patients']} patients, {inv['both_states']} with both states"),
 ("8.3 preprocess; locked Phase 3 features; exclusions listed", pre["PASS_8_3"],
  f"{pre['hemispheres_paired']} hemispheres, {len(pre['exclusions'])} exclusions, log10 k^2 {pre['log10_k2']:+.2f}"),
 ("8.4 posteriors with npe_final.pt (no retraining), both states; PPC distances reported",
  post["all_finite"] and post["n_posteriors"] == 2 * pre["hemispheres_paired"],
  f"{post['n_posteriors']} posteriors ({post.get('n_projected', 0)} projected, {post['n_ood_flagged']} OOD); "
  f"PPC median LSD {ppc['median_lsd_posterior']:.3f} vs limit {ppc['limit']:.3f}"),
 ("8.5 paired MedOff vs MedOn Wilcoxon, Holm over 3; effect size and CI recorded", len(sh["rows"]) == 9, "off_on_shift.csv"),
 ("Forward F1: every planned output present and complete", fw["F1"]["PASS"], ""),
 ("Forward F2: Results numbers in tables/phase8_summary_numbers.csv", fw["F2"]["PASS"], f"{fw['F2']['numbers']} numbers"),
 ("Forward F3: locked tools only (verify_locked 0-7, clean tree)", fw["F3"]["PASS"], ""),
 ("Forward F4: storage rule; deleted source files listed with SHA-256", fw["F4"]["PASS"], "")]
gate = {"all five steps done": all(x[1] for x in steps[:5]), "locked tools only": fw["F3"]["PASS"], "forward checks": fw["PASS"]}
ok = all(gate.values())
prim = [r for r in sh["rows"] if r["analysis"].startswith("primary")]
L = ["# Phase 8 gate report: real-data check (OpenNeuro ds004998, resting STN-LFP)", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.", "",
     "| Step | Result | Measured |", "|---|---|---|"] + [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in steps]
L += ["", "## Findings (reported whatever they are)", "",
      f"- Posterior predictive check: median LSD {ppc['median_lsd_posterior']:.3f} vs limit {ppc['limit']:.4f} "
      f"({len(ppc['hemispheres_above_limit'])}/{pre['hemispheres_paired']} hemispheres above); prior reference "
      f"{ppc['median_lsd_prior_reference']:.3f}; dev cohort (4.3) {ppc['phase4_dev_median_lsd_posterior']:.4f}. Model-mismatch finding.",
      f"- Out of distribution: {post['n_ood_flagged']}/{post['n_posteriors']} lead-states flagged; "
      f"{post.get('n_projected', 0)} lead-states needed projection onto the prior box (CHANGE_LOG 8.4 amendment).",
      f"- Expected direction (pd lower in MedOn): {'CONFIRMED' if sh['expected_pd_lower_on_confirmed'] else 'NOT confirmed'}.", "",
      "| Parameter (primary, hemispheres) | Median Δ on−off [95% CI] | Holm p | r |", "|---|---|---|---|"]
L += [f"| {r['parameter']} | {r['median_diff_on_minus_off']:+.3f} [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | {r['p_holm']:.3g} | "
      f"{r['rank_biserial']:+.2f} |" for r in prim]
L += ["", "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"] + [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS' if ok else 'FAIL'}**", "",
      "Supportive evidence only, never a validation of the virtual cohort (plan). Deviations and findings: CHANGE_LOG (Phase 8 entries)."]
(RES / "GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in steps:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else 'FAIL'}  {k}")
print("PHASE 8 GATE PASS" if ok else "PHASE 8 GATE FAIL")
sys.exit(0 if ok else 1)
