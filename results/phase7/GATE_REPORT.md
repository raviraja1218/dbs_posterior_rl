# Phase 7 gate report: locked test-set evaluation

Generated 2026-12-18 19:26 UTC at commit `8d510ef36d54`. Frozen at the lock; never edited.

| Step | Result | Measured |
|---|---|---|
| 7.0 posterior-randomised RL for every test patient (recordings only; seal unchanged) | PASS | 450 policies, 24.2 h, seal unchanged True |
| 7.1 unseal; all 8 controllers on 150 test patients x 20 episodes; H1 on test | PASS | 51,000 episodes; post_cond -161.2, continuous -160.9 |
| 7.2 robustness (H4): mean-field fits, all controllers, drop per controller | PASS | 141/150 usable fits (9 failures listed) |
| 7.3 ablations on all test patients with frozen policies | PASS | 7 simulated + lambda [0.25, 1.0] |
| 7.4 Sobol indices with CIs for every parameter; map drawn | PASS | N 512, 6144 sets |
| 7.5 statistics as pre-registered: verdict, p, effect size, CI for every hypothesis | PASS | statistics_all.csv |
| Forward F1: every planned table present and complete | PASS |  |
| Forward F2: scalar Results numbers in tables/phase7_summary_numbers.csv | PASS | 110 numbers |
| Forward F3: sealed files unchanged since unsealing | PASS | 2 files |

## Hypothesis verdicts (pre-registered; reported whatever they are)

| Hypothesis | Verdict |
|---|---|
| H1 | DOES NOT HOLD |
| H2 | DOES NOT HOLD |
| H3 | DOES NOT HOLD |
| H4 | DOES NOT HOLD |

## H2 comparisons (posterior-conditioned minus each; Holm over 7)

| vs | Median [95% CI] | Holm p | r | Better | Verdict |
|---|---|---|---|---|---|
| continuous | -0.43 [-1.52, +0.92] | 4.6e-01 | -0.07 | 73/150 | DOES NOT HOLD |
| single | +56.93 [+53.35, +60.04] | 1.6e-25 | +1.00 | 150/150 | HOLDS |
| dual | +53.36 [+50.57, +56.52] | 1.6e-25 | +1.00 | 150/150 | HOLDS |
| pi | +56.73 [+52.99, +61.70] | 1.6e-25 | +1.00 | 150/150 | HOLDS |
| nominal | +2.69 [+1.79, +3.16] | 1.5e-08 | +0.54 | 109/150 | HOLDS |
| prior_rand | +3.79 [+2.70, +4.55] | 3.3e-16 | +0.78 | 124/150 | HOLDS |
| post_rand | +9.21 [+7.63, +10.07] | 1.6e-25 | +1.00 | 148/150 | HOLDS |

## Gate (Execution Plan)

| Item | Result |
|---|---|
| every evaluation complete | PASS |
| statistics computed by the pre-registered plan only | PASS |
| verdicts for H1-H4 recorded | PASS |
| forward checks | PASS |

**Gate: PASS**

Deviations and findings on record: results/CHANGE_LOG.md (Phase 7 entries).
