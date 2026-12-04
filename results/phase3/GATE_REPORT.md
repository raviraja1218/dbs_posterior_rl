# Phase 3 gate report: features and neural posterior estimator

Generated 2026-12-04 18:00 UTC at commit `8cb0f1ab04aa`. Frozen at the lock; never edited.

| Target | Result | Measured |
|---|---|---|
| 3.1 unit tests pass; features recover known peak frequency and exponent | PASS | ======================== 32 passed, 1 warning in 6.09s ========================= |
| 3.2 T1 0 missing values (bank and cohort) | PASS | bank 0, cohort 0 |
| 3.2 T2 FOOOF R2 >= 0.90 for >= 95% of items | FAIL | 0.087 (median 0.855); DEVIATION: descriptive |
| 3.2 T3 every feature |Spearman| >= 0.10 with a parameter | PASS | beta_peak_power 0.40, beta_peak_freq 0.30, aperiodic_exponent 0.27, aperiodic_offset 0.62, burst_rate_hz 0.19, burst_mean_dur_ms 0.19 |
| 3.3 pilot NPE: converges; loop gains correlate with truth | FAIL | g_stn_gpe rho 0.066; ensemble also failed; DEVIATION: carried to H1 |
| 3.4 full NPE converged; chosen on held-out log-probability | PASS | B_cnn: higher mean held-out log-probability: B - A = 3.199 (95% CI 3.158 to 3.238) on 10000 held-out bank items |
| 3.5 calibration, single model (PREREGISTERED criteria) | FAIL | joint coverage 50% 0.436 / 90% 0.877 |
| 3.5 calibration, ensemble of 5 (PREREGISTERED criteria; plan remedy) | PASS | SBC bins out max 1; joint 50% 0.503 / 90% 0.904; marginal min 50% 0.470 / 90% 0.885 |
| Forward F1: frozen estimator on 10 dev patients, samples inside prior | PASS | B_cnn_ensemble5 |
| Forward F2: band-power-only estimator runs on 10 dev patients | PASS | held-out mean log q 1.551 |
| Forward F3: test patient posterior from recording only; seal unchanged | PASS | seal unchanged True |

## Gate (Execution Plan)

| Item | Result |
|---|---|
| features fixed (3.1 tests, 3.2 T1 and T3) | PASS |
| one estimator chosen and frozen (3.4; npe_final.pt) | PASS |
| calibration passed (3.5, preregistered criteria) | PASS |
| forward checks | PASS |

**Gate: PASS**

## Failures and deviations on record (results/CHANGE_LOG.md)

1. Step 3.2 T2 FAILED (FOOOF R2 >= 0.90 for 95% of 4 s windows; 8.7% reached it). A pre-declared fix rule found no allowed fix: a lower-variance estimator broke the 3.1 accuracy tolerances, and no window length up to 30 s reached the target. Cause: spectral-estimation variance of short recordings. Deviation (author's standing instruction): T2 made descriptive; pipeline unchanged; calibration (3.5) is the operative check.
2. Step 3.3 FAILED (pilot: g_stn_gpe posterior-mean rho 0.066, one-sided p 0.0018 > 0.001); data checks clean; an ensemble of 5 gave the same answer. 'Fewer parameters' not applied (it cannot change the g_stn_gpe marginal without re-simulating). Deviation: all 10 parameters kept; weak g_stn_gpe identifiability carried to H1. The full model B raises its rho to 0.17.
3. Step 3.5 first run used non-preregistered criteria; re-judged under the PREREGISTRATION row, the single model failed on joint 50% coverage (0.436 < 0.45). Plan remedy in order: data checks (clean), then an ensemble of 5 model-B NPEs, which passes. npe_final.pt = the ensemble (single model kept as npe_final_single.pt).
4. Model choice (3.4): B_cnn, higher mean held-out log-probability: B - A = 3.199 (95% CI 3.158 to 3.238) on 10000 held-out bank items.

## Frozen outputs

- Feature pipeline: `src/dbsrl/features/` (unit tests `tests/test_features.py`).
- Estimator: `results/phase3/models/npe_final.pt` (EnsemblePosterior of 5 NSF + 1D-CNN NPEs; input: 100-bin log spectrum, median over 4 s windows for 60 s recordings; output: prior-v2 unit cube).
- Band-power-only estimator (Phase 7 ablation): `results/phase3/models/npe_bp.pt`.
- The 150 test truths remain sealed; opened next in step 7.1.
