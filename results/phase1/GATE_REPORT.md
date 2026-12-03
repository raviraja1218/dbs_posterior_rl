# Phase 1 Gate Report

Simulator: `src/dbsrl/simulator`, version in every output's provenance. Decisions and disclosures: `results/CHANGE_LOG.md` (Phase 1 entries).

| Step | Result | Gates | Evidence | Paper |
|---|---|---|---|---|
| 1.1 Single neurons vs authors' code | **PASS** | T1: PASS | `metrics/neuron_check.json` | S1 Fig, S1 Table |
| 1.2 Network healthy vs PD | **PASS** | G1_rates_vs_reference: PASS, G2_direction: PASS, G4_band_power_ratio: PASS, G5_peak_only_in_pd: PASS | `metrics/network_check.json` | Fig 2A-B |
| 1.3 DBS effect and recording model | **PASS** | G1_130Hz_reduction: PASS, G2_20Hz_no_reduction: PASS, G3_device_1f_and_peak: PASS | `metrics/dbs_check.json` | Fig 2C-D |
| 1.4 dt halving and Brian2 | **PASS** | A1_dt_rates: PASS, A2_dt_beta_power: PASS, B1_brian2_rates: PASS, B2_brian2_peak_freq: PASS | `metrics/numerics_check.json` | S2 Fig |
| 1.5a Mean-field beta | **PASS** | M1_pd_beta_peak: PASS, M2_power_ratio: PASS | `metrics/meanfield_check.json` | Fig 2E |
| 1.5b GPU throughput | **PASS** | gate_T1: PASS | `metrics/throughput.json` | S3 Fig, Methods |
| Forward checks F1-F3 | **FAIL** | F1_prior_robustness: PASS, F2_amplitude_switching: PASS, F3_meanfield_fit: FAIL | `metrics/forward_checks.json` | (Phases 2, 5, 7) |

**Phase 1 overall: FAIL**
