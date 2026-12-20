# Phase 8 gate report: real-data check (OpenNeuro ds004998, resting STN-LFP)

Generated 2026-12-20 07:12 UTC at commit `2320ed8ac9ae`. Frozen at the lock; never edited.

| Step | Result | Measured |
|---|---|---|
| 8.1 download resting-state recordings (ds004998), streamed; source files deleted | PASS | 40 recordings; no .zip/.fif/.part left |
| 8.2 verify inventory (patients, both states, 2 kHz, LFP channels, rest >= 60 s); checksums | PASS | 20 patients, 20 with both states |
| 8.3 preprocess; locked Phase 3 features; exclusions listed | PASS | 22 hemispheres, 0 exclusions, log10 k^2 +12.96 |
| 8.4 posteriors with npe_final.pt (no retraining), both states; PPC distances reported | PASS | 44 posteriors (12 projected, 44 OOD); PPC median LSD 0.478 vs limit 0.118 |
| 8.5 paired MedOff vs MedOn Wilcoxon, Holm over 3; effect size and CI recorded | PASS | off_on_shift.csv |
| Forward F1: every planned output present and complete | PASS |  |
| Forward F2: Results numbers in tables/phase8_summary_numbers.csv | PASS | 99 numbers |
| Forward F3: locked tools only (verify_locked 0-7, clean tree) | PASS |  |
| Forward F4: storage rule; deleted source files listed with SHA-256 | PASS |  |

## Findings (reported whatever they are)

- Posterior predictive check: median LSD 0.478 vs limit 0.1184 (22/22 hemispheres above); prior reference 0.731; dev cohort (4.3) 0.1199. Model-mismatch finding.
- Out of distribution: 44/44 lead-states flagged; 12 lead-states needed projection onto the prior box (CHANGE_LOG 8.4 amendment).
- Expected direction (pd lower in MedOn): NOT confirmed.

| Parameter (primary, hemispheres) | Median Δ on−off [95% CI] | Holm p | r |
|---|---|---|---|
| g_stn_gpe | -0.004 [-0.023, +0.013] | 1 | -0.16 |
| g_gpe_stn | +0.001 [-0.049, +0.029] | 1 | -0.06 |
| pd | +0.005 [-0.022, +0.014] | 1 | +0.04 |

## Gate (Execution Plan)

| Item | Result |
|---|---|
| all five steps done | PASS |
| locked tools only | PASS |
| forward checks | PASS |

**Gate: PASS**

Supportive evidence only, never a validation of the virtual cohort (plan). Deviations and findings: CHANGE_LOG (Phase 8 entries).
