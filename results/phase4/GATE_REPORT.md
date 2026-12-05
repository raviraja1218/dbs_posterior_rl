# Phase 4 gate report: patient inference and identifiability (H1)

Generated 2026-12-05 03:55 UTC at commit `9ad71cd17d23`. Frozen at the lock; never edited.

| Target | Result | Measured |
|---|---|---|
| 4.1 every dev posterior valid; no sample outside the prior | PASS | 100 posteriors x 1000 samples, 0 invalid |
| 4.2 shrinkage, z-scores, recovery error computed for all parameters | PASS | 20 parameter x state rows, all finite |
| 4.3 median log-spectral distance below the pre-registered limit | FAIL | 0.1199 vs 0.1184 (50% of between-patient median 0.2368); 27/50 patients above (tables/ppc_per_patient.csv) |
| 4.3 diagnosis: noise floor (true parameters, new networks) [descriptive] | PASS | O1 0.0947, O2 0.0778; outcome (b) |
| 4.3 diagnosis: posterior median vs truth [descriptive] | PASS | P1 0.1042, P1/O1 1.100; outcome (c1): excess = posterior width |
| 4.3 supplementary: recalibrated posterior PPC (not used for any verdict) | PASS | 0.1108; s_k 0.50-0.80; CV coverage error 0.152 -> 0.082 |
| 4.4 H1 verdict recorded per parameter (threshold 0.5) | PASS | 3/10 identifiable: g_gpe_stn 0.938, I_gpe_app 0.863, noise_sd 0.761 |
| 4.5 test posteriors from recordings only; sealed checksum unchanged | PASS | 300 posteriors x 1000 samples, 0 invalid; seal unchanged True |
| Forward: RL input format (length 20, finite, PARAM_NAMES order) | PASS | log-SD range [-3.14, -1.20] |

## Gate (Execution Plan)

| Item | Result |
|---|---|
| all posteriors computed (4.1 dev, 4.5 test) | PASS |
| H1 recorded (4.4) | PASS |
| sealed checksum unchanged | PASS |
| forward checks | PASS |

**Gate: PASS**

## H1 (step 4.4)

| Parameter | Median shrinkage OFF [95% CI] | H1 | Recalibrated (supplementary) |
|---|---|---|---|
| g_gpe_stn | 0.938 [0.933, 0.944] | PASS | 0.965 |
| I_gpe_app | 0.863 [0.843, 0.881] | PASS | 0.929 |
| noise_sd | 0.761 [0.736, 0.800] | PASS | 0.940 |
| g_str_gpe | 0.471 [0.424, 0.502] | FAIL | 0.810 |
| pd | 0.446 [0.364, 0.545] | FAIL | 0.713 |
| g_ctx_stn | 0.338 [0.301, 0.369] | FAIL | 0.762 |
| g_gpe_gpe | 0.272 [0.236, 0.315] | FAIL | 0.796 |
| g_gpi_th | 0.257 [0.208, 0.365] | FAIL | 0.767 |
| I_stn_bias | 0.050 [0.036, 0.068] | FAIL | 0.392 |
| g_stn_gpe | 0.032 [0.015, 0.042] | FAIL | 0.696 |

## Failures and deviations on record (results/CHANGE_LOG.md)

1. Step 4.3 FAILED as per plan: median posterior-predictive LSD 0.1199 vs pre-registered limit 0.1184 log10 units; threshold unchanged. A first run misread the relative limit as an absolute 50 and printed a false PASS; it was withdrawn (logs/p4_3_PARSE_ERROR.log) and recomputed from the saved simulations.
2. Diagnosis with pre-declared rules: the true parameters re-simulated on new networks score 0.0947 (below the limit; outcome b: inference-related); the posterior median scores 0.1042 (P1/O1 1.100, at the 1.10 cut; outcome c1): the excess is the WIDTH of the posterior, consistent with the underconfidence documented in Phase 3 (estimator trained on 4 s windows, applied to the 60 s median spectrum).
3. A coverage-fitted recalibration (per-parameter contraction toward the median, s_k 0.50-0.80) passes the same check (0.1108). It is NOT in the Execution Plan, so it is SUPPLEMENTARY only: the official posterior for 4.4, 4.5 and the RL input is the plan's (locked estimator). Recalibrated summaries are in tables/posterior_summaries_recal_supplementary.csv.
4. H1 is evaluated on the plan's (wider, conservative) posterior; borderline FAILs whose bootstrap CI reaches 0.5 are reported as such. The identifiable set matches the expectation recorded before the run.

## Frozen outputs

- Posteriors: `results/phase4/posteriors/dev/posteriors_dev.npz`, `results/phase4/posteriors/test/posteriors_test.npz` (1,000 samples).
- RL input: `results/phase4/tables/posterior_summaries.csv` / `results/phase4/posteriors/posterior_summaries.npz` (200 patients x OFF/ON x 20: unit-space means then log-SDs, PARAM_NAMES order).
- H1: `results/phase4/tables/identifiability_H1.csv`; Fig 3A/3B/3D and Fig S6 in `results/phase4/figures/`.
- The 150 test truths remain sealed; opened next in step 7.1.
