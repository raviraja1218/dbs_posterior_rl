
## 2026-12-03 — Phase 1, forward check F3 failed; fix and re-run (Phase 1 not yet locked)
- **Official result.** The first official run of F3 on the GPU fitted 1 of 5 targets (max-normalised errors
  1.45, 1.14, 1.31, 1.07 and 0.69), so F3 FAILED. The CPU dry run had fitted 3 of 5. Every other Phase 1
  gate and forward check passed. That record is kept: the forward-check results are in Git history at the
  commit "Phase 1 forward checks".
- **Diagnosis.** The misses came mainly from the beta-burst features, where mean-field bursts last ~50 ms
  against ~41 ms in the spiking model, and from the aperiodic exponent.
  - Holgado's fixed time constants make the envelope dynamics of the mean-field oscillation too slow.
  - Each candidate was scored on a single 9 s run. The burst and exponent estimates are noisy at that
    length, so the search picked lucky candidates and CPU and GPU disagreed.
- **Fix** (procedure only; the pass rule is unchanged: ≥ 3/5 targets, peak within 3 Hz, other features
  within 25%):
  1. The τ_S and τ_G scales (0.5–2) are added as fit parameters, as `meanfield.tau_scale_S` and
     `tau_scale_G`. Their default of 1 reproduces Holgado, so step 1.5a outputs are unchanged.
  2. Each candidate is scored on 20 s instead of 9 s.
  3. The search runs 10 rounds instead of 8.
  4. The final candidate is re-evaluated on fresh noise, and only that re-evaluation is scored. This is
     stricter than before.
- **Development test** of the fix on seeds 200–204 (re-evaluated errors 1.28, 0.83, 0.72, 0.85 and 0.79):
  4 of 5 fitted.
- **Official re-run** on the same official targets (seeds 910–914); F1 and F2 re-run unchanged.
