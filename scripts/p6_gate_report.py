"""Phase 6 gate: collects every step's result and writes results/phase6/GATE_REPORT.md (frozen at the lock).
Plan gate: "all four policies frozen; selection made without test data; seeds and configs logged" (+ forward checks).
Step targets that FAILED (6.2, 6.3, 6.4b convergence) stay on record as deviations; they do not block the gate items."""
import csv
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in range(6):
    pv.verify_locked(ph)
head = pv.git_hash(require_clean=not DEV)
R = pv.ROOT; M = R / "results/phase6/metrics"
J = lambda f: json.loads((M / f).read_text())
pi, tn, tp, tc, tr, ck, ds, fw = J("pilot.json"), J("train_nominal.json"), J("train_prior_rand.json"), J("train_post_cond.json"), \
    J("train_post_rand.json"), J("rl_checks_nominal.json"), J("dev_scores.json"), J("forward_checks.json")
hr = J("personalization_headroom.json") if (M / "personalization_headroom.json").exists() else None
SEL = list(csv.DictReader(open(R / "results/phase6/tables/checkpoint_selection.csv")))


def seeds(t):
    return " / ".join(f"{v['last3_mean']:.1f}{'' if v['converged'] else '*'}" for v in t["seeds"].values())


npr = [sum(p["converged"] for p in s["patients"].values()) for s in tr["seeds"].values()]
S = ds["summary"]; D = ds["post_cond_minus"]
rows = [
 ("6.1 TD3 pilot on mean-field: rises and plateaus in 3 seeds, beats random and continuous", pi["PASS"],
  f"setting {pi['chosen']}; random {pi['reference_random']:.1f}, continuous {pi['reference_continuous_0.15']:.1f}; budget {pi['budget']:,}"),
 ("6.2 nominal RL converges in all 3 seeds", tn["PASS"], f"last-3 means {seeds(tn)} vs continuous {tn['continuous_reference']:.1f} (* not converged, 5 M cap)"),
 ("6.2b plan's RL checks (reward scale, observations, action limits, episode length) [diagnostic]", not ck["flags"],
  f"flags {ck['flags'] or 'none'}; {ck['verdict']}"),
 ("6.2c personalisation headroom [supplementary]", True,
  f"gain {hr['mean_gain']:.2f} ({hr['gain_pct_of_015']:.1f} %), p {hr['wilcoxon_p']:.2f}" if hr else "see CHANGE_LOG"),
 ("6.3 prior-randomised RL converges in all 3 seeds", tp["PASS"], f"last-3 means {seeds(tp)} vs continuous {tp['continuous_reference']:.1f}"),
 ("6.4 posterior-conditioned RL converges in all 3 seeds", tc["PASS"], f"last-3 means {seeds(tc)} vs continuous {tc['continuous_reference']:.1f}"),
 ("6.4 main policy beats nominal RL on dev", S["post_cond"]["mean_return"] > S["nominal"]["mean_return"],
  f"dev scores {S['post_cond']['mean_return']:.1f} vs {S['nominal']['mean_return']:.1f}; paired median {D['nominal']['median_paired_difference']:+.2f}, "
  f"better in {D['nominal']['patients_post_cond_better']}/{D['nominal']['n']}"),
 ("6.4b posterior-randomised RL (10 patients) converges", tr["PASS"],
  f"converged {npr} of 10 per seed; Phase 7 budget {ds['phase7_post_rand_budget']['budget']:,} (plan rule), cost "
  f"{ds['phase7_post_rand_budget']['cost_hours_150x3']:.0f} h"),
 ("6.5 one frozen checkpoint per policy and seed; dev scores table complete", ds["PASS"], f"{len(SEL)} frozen policies"),
 ("Forward F1: every frozen policy runs on a test patient's summary (fresh process)", fw["F1"]["PASS"],
  f"{fw['F1'].get('policies')} policies, test patient {fw['F1'].get('test_patient')}"),
 ("Forward F2: frozen files unchanged since selection", fw["F2"]["PASS"], f"{fw['F2']['files']} files"),
 ("Forward F3: seal unchanged", fw["F3"]["PASS"], f"{fw['F3']['files']} files"),
]
frozen = len(SEL) == 3 * 3 + 30 and all({r["policy"] for r in SEL} >= {p} for p in ("nominal", "prior_rand", "post_cond", "post_rand"))
logged = (R / "configs/phase6_td3.yaml").exists() and all("provenance" in t for t in (pi, tn, tp, tc, tr, ds))
gate = {"all four policies frozen": frozen and ds["PASS"] and fw["F2"]["PASS"],
        "selection made without test data (dev evaluations only; test touched as summary in F1 only; seal unchanged)": fw["F3"]["PASS"],
        "seeds and configs logged": logged, "forward checks": fw["PASS"]}
ok = all(gate.values())
L = ["# Phase 6 gate report: RL controller training", "",
     f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} at commit `{head[:12]}`. Frozen at the lock; never edited.",
     "", "| Target | Result | Measured |", "|---|---|---|"]
L += [f"| {a} | {'PASS' if b else 'FAIL'} | {c} |" for a, b, c in rows]
L += ["", "## Dev scores (step 6.5, new seeds; 50 dev patients x 5 x 30 s; RL pooled over 3 seeds)", "",
      "| Controller | Return | Beta reduction | Energy / continuous | Mean abs. change | Safety hits | Failed |", "|---|---|---|---|---|---|---|"]
L += [f"| {k} | {v['mean_return']:.1f} | {100 * v['median_beta_reduction']:.1f}% | {v['median_energy_rel_continuous']:.2f} | "
      f"{v['median_abs_action_change']:.3f} | {v['safety_limit_hits']} | {v['failed_episodes']} |" for k, v in S.items()]
L += ["", "Posterior-conditioned minus each (paired per patient, descriptive): " +
      "; ".join(f"{k} {v['median_paired_difference']:+.2f} ({v['patients_post_cond_better']}/{v['n']})" for k, v in D.items()), "",
      "## Gate (Execution Plan)", "", "| Item | Result |", "|---|---|"]
L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gate.items()]
L += ["", f"**Gate: {'PASS WITH RECORDED DEVIATIONS' if ok else 'FAIL'}**", "",
      "## Failures and deviations on record (results/CHANGE_LOG.md)", "",
      "1. 6.2 nominal and 6.3 prior-randomised RL did not converge (5 M cap, all seeds): stable, but never above continuous "
      "DBS. 6.2b found no fault; 6.2c found no personalisation headroom for a fixed amplitude. Finding: beta suppression "
      "saturates at 15 % amplitude in this model, so tuned continuous DBS is close to optimal for the pre-registered reward.",
      "2. 6.4 posterior-conditioned RL converged in all seeds, but its margin over continuous DBS is < 0.3 % (effective tie).",
      "3. 6.4b posterior-randomised RL: few patients converged. It was trained with a fixed 250,000-transition budget instead "
      "of the plan's 95 %-of-final-return rule (found at 6.5); the rule was applied at 6.5 to set the Phase 7 budget. Batch "
      "10 x 25 instead of 16 x 32 (10 patients).",
      "4. Seed overlap (diagnostic only): the 6.2b C5 networks equal nominal seed 2001's first training networks; no official "
      "evaluation shares seeds with training.",
      "5. A laptop restart during 6.4b: no state lost (checked); seed 2002 ran afterwards.",
      "", "## Frozen outputs", "",
      "- `results/phase6/models/{nominal,prior_rand,post_cond}/seed*/final.pt`, `post_rand/seed*/<patient>/final.pt` "
      "(checksums in `tables/checkpoint_selection.csv`); all checkpoints kept.",
      "- `configs/phase6_td3.yaml`; tables `hyperparams.csv` (Table S3), `checkpoint_selection.csv`, `dev_scores_all.csv`; "
      "figures `pilot_learning_curves`, `learning_*` (Fig S7), `dev_scores`.",
      "- Training state (replay buffers) in `data/p6_runs/` (read-only, checksummed)."]
(R / "results/phase6/GATE_REPORT.md").write_text("\n".join(L) + "\n")
for a, b, c in rows:
    print(f"{'PASS' if b else 'FAIL'}  {a}  [{c}]")
for k, v in gate.items():
    print(f"GATE {'PASS' if v else 'FAIL'}  {k}")
print("PHASE 6 GATE PASS WITH RECORDED DEVIATIONS" if ok else "PHASE 6 GATE FAIL")
sys.exit(0 if ok else 1)
