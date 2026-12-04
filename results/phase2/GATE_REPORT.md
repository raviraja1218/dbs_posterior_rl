# Phase 2 gate report: virtual cohort and simulation bank

Generated 2026-12-04 09:11 UTC at commit `b522c18755fd`. This file is frozen at the lock and never edited.

| Target | Result | Measured |
|---|---|---|
| 2.1 prior: order, justification, support, population inside, ON < OFF (prior v2) | PASS | trimmed pd, g_gpi_th, I_stn_bias, I_gpe_app; est. invalid 0.065 -> 0.0083 |
| 2.2 C1 no NaN/inf, |V| < 200 mV | PASS | 100/100 |
| 2.2 C2 >= 90% physiological | PASS | 0.99 |
| 2.2 C3 >= 30% beta peak | PASS | 0.82 |
| 2.2 C4 prior predictive coverage >= 0.95 (amended, deviation) | PASS | PD 1.00, OFF 1.00, ON 1.00 |
| 2.3 K1 all 200 patients valid | PASS | 200/200, redraws 0 |
| 2.3 K2 >= 30% OFF beta peak | PASS | 0.925 |
| 2.3 K3 OFF/ON spectra in pilot envelope >= 0.95 | PASS | 1.00 / 1.00 |
| 2.3 split 50 dev / 150 test | PASS | 50 / 150 |
| 2.4 stage 1: |valid - pilot| <= 0.02, size <= 40 GB | PASS | valid 0.978 vs 0.99 (diff 0.012), 0.02 GB |
| 2.4 stage 2: |valid - pilot| <= 0.02, size <= 40 GB | PASS | valid 0.9774 vs 0.99 (diff 0.0126), 0.139 GB |
| 2.4 stage 3: |valid - pilot| <= 0.02, size <= 40 GB | PASS | valid 0.977 vs 0.99 (diff 0.013), 2.657 GB |
| 2.4 all three stages present | PASS | 1k / 10k / 200k |
| 2.5 audit: provenance, seal, seeds, storage | PASS | deleted (no provenance): 1 |
| Gate: test truths sealed, checksum unchanged | PASS | SHA-256 vs results/phase2/logs/sealing.txt |
| Gate: dataset folders read-only | PASS | 0 writable paths |
| Forward F1: 1,000 bank items -> device layer -> six features, 0 missing | PASS | missing 0; no-peak rule used 236 |
| Forward F2: dev vs test, Holm-corrected p >= 0.01 (16 tests) | PASS | min corrected p 1.000 |

**Gate: PASS**

## Deviations and failures on record (results/CHANGE_LOG.md)

1. Step 2.1: `I_stn_bias` corrected from U(-2, 2) to U(-0.25, 0.45) before any sampling (±50% isolated-STN rule).
2. Step 2.2: C4 amended with the author's approval (healthy coverage descriptive; population OFF/ON coverage added) after the first pilot failed C4 (healthy 0.61).
3. Step 2.2: jaxlib segfaults on a second GPU simulation in one process (WSL); every simulation now runs in its own worker process. No effect on results.
4. Step 2.4 stage 1 FAILED with prior v1 (valid 0.935 vs pilot 0.98). Per the Execution Plan the prior was revised (step 2.1b: binomial-test trims of pd, g_gpi_th, I_stn_bias, I_gpe_app), all prior-v1 Phase 2 data archived unopened in data/superseded_prior_v1 and results/superseded_prior_v1_phase2, and steps 2.1-2.4 re-run on new seeds under unchanged thresholds.
5. Observation for H1: the ON analogue does not lower LFP beta within patient (median ON/OFF ratio 0.993).
6. Phase 3 carry-forward: no-peak rule for beta peak features (forward check F1); NPE trains on bank items with valid = True; invalid items stay in the bank, flagged.

## Seal

The 150 test truths (`data/p2_cohort/test_SEALED/`) were never opened. They are opened next in step 7.1.
