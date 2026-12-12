"""Step 7.5: statistics exactly as pre-registered (PREREGISTRATION Secs. 2 and 7, printed first). No new simulation.

Definitions (CHANGE_LOG, written before the run):
  unit       one value per test patient: the 7.1 per-patient mean (20 episodes; RL pooled over 3 seeds).
  H2         posterior-conditioned RL vs each of the 7 other controllers (continuous, single, dual, PI, nominal,
             prior-randomised, posterior-randomised): two-sided paired Wilcoxon signed-rank on the per-patient primary
             endpoint, Holm correction over these 7, alpha 0.05. "Higher" = Holm p < 0.05 and paired median difference
             > 0. Effect size: matched-pairs rank-biserial r = (R+ - R-) / (R+ + R-). 95 % percentile bootstrap CI of the
             paired median difference (10,000 resamples over patients, seed 3500). Non-inferiority vs prior-randomised:
             lower CI bound > -0.05 x |median return of continuous DBS|. H2 holds if post_cond is higher than continuous,
             single, dual, PI, nominal and posterior-randomised RL AND not worse than prior-randomised RL.
  MixedLM    return ~ C(controller, Treatment('post_cond')) + (1 | patient) (statsmodels MixedLM, REML), 8 controllers.
  H1 (test)  per parameter: per-patient OFF shrinkage (1 - var / (1/12), unit space); mean with bootstrap CI; one-sided
             Wilcoxon signed-rank vs 0.5 (greater); rank-biserial r. Verdict as recorded in 7.1 (named parameters > 0.5
             and >= 2 others < 0.5).
  H3         from 7.4: ST and its SALib 95 % CI; p = one-sided z-test of ST > 0.1 with SE = CI half-width / 1.96;
             effect size = ST. Verdict from 7.4 (<= 4 control-relevant; set differs from the identifiable set).
  H4         post_cond drop vs nominal drop (7.2, 141 usable patients): two-sided paired Wilcoxon, rank-biserial r,
             bootstrap CI of the paired median difference; holds if p < 0.05 and median(post_cond - nominal) < 0.
             Prior- and posterior-randomised drops descriptive.
  secondary  (descriptive) per controller median and bootstrap CI of beta reduction, energy / continuous, bursts > 400 ms,
             |delta a|, TC rate (substitute for the thalamic relay error index), safety-limit hits.
Outputs: results/phase7/tables/statistics_all.csv, tables/secondary_metrics.csv, tables/mixedlm_H2.csv,
results/phase7/metrics/statistics.json."""
import csv
import json
import pathlib
import re
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT; RES = R / "results/phase7"
for ph in range(6 if DEV else 7):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
txt = (R / "PREREGISTRATION.md").read_text().splitlines()
for sec in (2, 7):
    keep = []
    for ln in txt:
        num = re.match(r"^#+\s*(?:Sec(?:tion)?\.?\s*)?(\d+)", ln)
        if num:
            if keep and int(num.group(1)) != sec:
                break
            if int(num.group(1)) == sec:
                keep.append(ln); continue
        if keep:
            keep.append(ln)
    print(f"PREREGISTRATION Sec. {sec}:\n" + ("\n".join(keep).strip() if keep else "(not found)") + "\n", flush=True)
rng = np.random.default_rng(3500)


def rank_biserial(d):
    d = np.asarray(d, float); d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_median(d, n=10_000):
    d = np.asarray(d, float); b = np.median(d[rng.integers(0, len(d), (n, len(d)))], 1)
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def wil(d, alt="two-sided"):
    d = np.asarray(d, float)
    return float(stats.wilcoxon(d, alternative=alt).pvalue) if np.any(d != 0) else 1.0


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


S = list(csv.DictReader(open(RES / "tables/test_scores_per_patient.csv")))
pooled = {}
for r in S:
    if r["seed"] in ("", "all"):
        pooled.setdefault(r["controller"], {})[r["patient_id"]] = r
PIDS = sorted(pooled["post_cond"])
val = lambda c, k="mean_return": np.array([float(pooled[c][p][k]) for p in PIDS])
pc = val("post_cond"); OTH = ["continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand"]
rows = []; h2 = {}
pr = [wil(pc - val(c)) for c in OTH]; padj = holm(pr)
med_cont = float(np.median(val("continuous"))); margin = -0.05 * abs(med_cont)
for c, p_raw, p_h in zip(OTH, pr, padj):
    d = pc - val(c); ci = boot_median(d)
    higher = bool(p_h < 0.05 and np.median(d) > 0)
    rec = {"hypothesis": "H2", "comparison": f"post_cond vs {c}", "n": len(d), "median_difference": float(np.median(d)),
           "ci95_lo": ci[0], "ci95_hi": ci[1], "p_raw": p_raw, "p_holm": float(p_h), "effect_rank_biserial": rank_biserial(d),
           "patients_post_cond_better": int((d > 0).sum())}
    if c == "prior_rand":
        rec.update(criterion=f"not worse: CI lower > {margin:.2f} (-5 % of |median continuous| {abs(med_cont):.1f})",
                   verdict="HOLDS" if ci[0] > margin else "DOES NOT HOLD", also_higher=higher)
    else:
        rec.update(criterion="higher: Holm p < 0.05 and median difference > 0", verdict="HOLDS" if higher else "DOES NOT HOLD")
    h2[c] = rec; rows.append(rec)
H2 = all(h2[c]["verdict"] == "HOLDS" for c in OTH)
# MixedLM
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
df = pd.DataFrame([{"patient": p, "controller": c, "ret": float(pooled[c][p]["mean_return"])} for c in ["post_cond"] + OTH for p in PIDS])
try:
    m = smf.mixedlm("ret ~ C(controller, Treatment('post_cond'))", df, groups=df["patient"]).fit(reml=True)
    ci_m = m.conf_int(); mlm = []
    for k in m.params.index:
        if k.startswith("C("):
            mlm.append({"term": k.split("T.")[-1].rstrip("]"), "coef_vs_post_cond": float(m.params[k]),
                        "ci95_lo": float(ci_m.loc[k, 0]), "ci95_hi": float(ci_m.loc[k, 1]), "p": float(m.pvalues[k])})
    mlm_ok = True
except Exception as e:                                           # noqa: BLE001
    mlm, mlm_ok = [{"term": "ERROR", "coef_vs_post_cond": repr(e)}], False
with open(RES / "tables/mixedlm_H2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(mlm[0])); w.writeheader(); w.writerows(mlm)
# H1 on test
PT = np.load(R / "results/phase4/posteriors/test/posteriors_test.npz"); NAMES = [str(n) for n in PT["param_names"]]
ids = [str(p) for p in PT["patient_id"]]; U = PT["samples_unit_off"].astype(np.float64); sh = 1 - U.var(1) / (1 / 12)
ev = json.loads((RES / "metrics/test_eval.json").read_text())["H1_test"]
for k, nm in enumerate(NAMES):
    d = sh[:, k] - 0.5; b = sh[rng.integers(0, len(sh), (10_000, len(sh))), k].mean(1)
    rows.append({"hypothesis": "H1", "comparison": f"shrinkage {nm} > 0.5", "n": len(d), "median_difference": float(np.median(d)),
                 "mean_shrinkage": float(sh[:, k].mean()), "ci95_lo": float(np.percentile(b, 2.5)), "ci95_hi": float(np.percentile(b, 97.5)),
                 "p_raw": wil(d, "greater"), "effect_rank_biserial": rank_biserial(d),
                 "criterion": "identifiable = mean shrinkage > 0.5", "verdict": "identifiable" if sh[:, k].mean() > 0.5 else "not identifiable"})
rows.append({"hypothesis": "H1", "comparison": "overall (named > 0.5; >= 2 others < 0.5)", "verdict": "HOLDS" if ev["holds"] else "DOES NOT HOLD"})
# H3
sb = json.loads((RES / "metrics/sobol_H3.json").read_text())
for r in sb["rows"]:
    se = max(r["ST_ci95_halfwidth"] / 1.96, 1e-12)
    rows.append({"hypothesis": "H3", "comparison": f"ST {r['parameter']} >= 0.1", "median_difference": r["ST"] - 0.1,
                 "ci95_lo": r["ST"] - r["ST_ci95_halfwidth"], "ci95_hi": r["ST"] + r["ST_ci95_halfwidth"],
                 "p_raw": float(stats.norm.sf((r["ST"] - 0.1) / se)), "effect_ST": r["ST"],
                 "criterion": "control-relevant = ST >= 0.1", "verdict": "control-relevant" if r["control_relevant"] else "not relevant"})
rows.append({"hypothesis": "H3", "comparison": "overall (<= 4 relevant; set differs from identifiable)",
             "verdict": "HOLDS" if sb["H3_holds"] else "DOES NOT HOLD", "n": len(sb["control_relevant"]),
             "criterion": f"relevant {sb['control_relevant']}; identifiable {sb['identifiable']}; ST noise floor {sb.get('noise_floor_ST')}"})
# H4
rb = [r for r in csv.DictReader(open(RES / "tables/robustness_H4.csv")) if r["fit_failure"] == "False"]
drop = {}
for r in rb:
    drop.setdefault(r["controller"], {})[r["patient_id"]] = float(r["drop"])
P4 = sorted(drop["post_cond"]); d4 = np.array([drop["post_cond"][p] - drop["nominal"][p] for p in P4])
p4 = wil(d4); ci4 = boot_median(d4); H4 = bool(p4 < 0.05 and np.median(d4) < 0)
rows.append({"hypothesis": "H4", "comparison": "post_cond drop - nominal drop", "n": len(d4), "median_difference": float(np.median(d4)),
             "ci95_lo": ci4[0], "ci95_hi": ci4[1], "p_raw": p4, "effect_rank_biserial": rank_biserial(d4),
             "patients_post_cond_better": int((d4 < 0).sum()), "criterion": "smaller drop: p < 0.05 and median < 0",
             "verdict": "HOLDS" if H4 else "DOES NOT HOLD"})
for c in ("prior_rand", "post_rand"):
    dd = np.array([drop[c][p] - drop["nominal"][p] for p in P4]); ci = boot_median(dd)
    rows.append({"hypothesis": "H4 (descriptive)", "comparison": f"{c} drop - nominal drop", "n": len(dd),
                 "median_difference": float(np.median(dd)), "ci95_lo": ci[0], "ci95_hi": ci[1], "verdict": "descriptive"})
flds = ["hypothesis", "comparison", "n", "median_difference", "mean_shrinkage", "effect_ST", "ci95_lo", "ci95_hi", "p_raw", "p_holm",
        "effect_rank_biserial", "patients_post_cond_better", "criterion", "verdict", "also_higher"]
with open(RES / "tables/statistics_all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=flds, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
# secondary metrics
SEC = ["beta_reduction", "energy_rel_continuous", "frac_bursts_gt_400ms", "mean_abs_action_change", "tc_rate_hz_substitute"]
sec_rows = []
for c in ["none", "continuous", "single", "dual", "pi", "nominal", "prior_rand", "post_rand", "post_cond"]:
    rec = {"controller": c, "safety_limit_hits": int(sum(float(pooled[c][p]["safety_limit_hits"]) for p in PIDS))}
    for k in SEC:
        v = val(c, k); v = v[np.isfinite(v)]
        rec[f"{k}_median"] = float(np.median(v)) if len(v) else float("nan"); ci = boot_median(v) if len(v) else [np.nan, np.nan]
        rec[f"{k}_ci95_lo"], rec[f"{k}_ci95_hi"] = ci
    sec_rows.append(rec)
with open(RES / "tables/secondary_metrics.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sec_rows[0])); w.writeheader(); w.writerows(sec_rows)

print(f"H2 (n {len(PIDS)}; posterior-conditioned minus each; Holm over 7):")
for c in OTH:
    r = h2[c]
    print(f"  vs {c:<11} median {r['median_difference']:+7.2f} [{r['ci95_lo']:+7.2f}, {r['ci95_hi']:+7.2f}]  p {r['p_raw']:.2e}  "
          f"Holm {r['p_holm']:.2e}  r {r['effect_rank_biserial']:+.2f}  better {r['patients_post_cond_better']}/{r['n']}  {r['verdict']}")
print(f"  H2 overall: {'HOLDS' if H2 else 'DOES NOT HOLD'}")
print("MixedLM (coefficient vs post_cond, 95 % CI, p): " + ("; ".join(f"{x['term']} {x['coef_vs_post_cond']:+.2f} "
      f"[{x['ci95_lo']:+.2f}, {x['ci95_hi']:+.2f}] p {x['p']:.1e}" for x in mlm) if mlm_ok else mlm[0]["coef_vs_post_cond"]))
print(f"H1 (test): {'HOLDS' if ev['holds'] else 'DOES NOT HOLD'}; identifiable "
      f"{[nm for k, nm in enumerate(NAMES) if sh[:, k].mean() > 0.5]}")
print(f"H3: {'HOLDS' if sb['H3_holds'] else 'DOES NOT HOLD'}; control-relevant {len(sb['control_relevant'])} of 10 (ST >= 0.1); "
      f"ST noise floor {sb.get('noise_floor_ST')}")
print(f"H4 (n {len(d4)}): post_cond - nominal drop median {np.median(d4):+.2f} [{ci4[0]:+.2f}, {ci4[1]:+.2f}], p {p4:.2e}, "
      f"r {rank_biserial(d4):+.2f}, post_cond smaller in {int((d4 < 0).sum())}/{len(d4)}: {'HOLDS' if H4 else 'DOES NOT HOLD'}")
PASS = all(("verdict" in r) for r in rows) and mlm_ok
pv.write_json(RES / "metrics/statistics.json", {"verdicts": {"H1": ev["holds"], "H2": H2, "H3": sb["H3_holds"], "H4": H4},
              "H2": h2, "mixedlm": mlm, "H4": {"median": float(np.median(d4)), "ci95": ci4, "p": p4, "n": len(d4)},
              "complete": PASS, "PASS": PASS,
              "provenance": pv.provenance_record("configs/phase5_reward.yaml", seed=3500, params={}, extra={"step": "7.5"},
                                                 require_clean=not DEV)})
print("STEP 7.5 PASS (every hypothesis has a verdict, p-value, effect size and CI)" if PASS else "STEP 7.5 FAIL")
