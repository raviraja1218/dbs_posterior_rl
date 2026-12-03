
## 2026-12-03 — Phase 1, forward check F3 failed three times; H4 model changed to Pavlides et al. 2015 (criterion unchanged)
- **Third official F3 run** (robust fit, Holgado model): fitted vs unfitted errors 0.99/3.99, 1.01/3.35,
  1.55/5.69, 1.70/2.87 and 1.14/3.34. Ratios 0.25, 0.30, 0.27, 0.59 and 0.34. F3a passed; F3b (every
  ratio ≤ 0.5) FAILED on one target. Recorded in Git history at "Phase 1 forward checks (third run:
  robust fit)". The 0.5 threshold is **not** changed.
- **Diagnosis (structural).** Holgado's model has STN and GPe only. The spiking STN LFP proxy is
  half cortical input (CTX→STN), and in the spiking PD network the cortex carries its own beta. A
  model with no cortical population cannot reproduce that component for every patient.
- **Fix, within the Execution Plan.** The Report specifies the H4 mean-field model as "[29, 33]". The H4
  "different world" (step 7.2) is now the cortex–basal-ganglia model of Pavlides, Hogan & Bogacz 2015
  [33]: STN, GPe, and cortical E and I populations, "resonance" model. Parameters are the published fit
  from ModelDB 184491 (`weights.mat` row 2, scaled as in `model_eqs.m`), implemented in
  `src/dbsrl/simulator/meanfield_pavlides.py`. Project additions match those of the Holgado model:
  OU fluctuation of the cortical drive C, a DBS pulse train on the STN input, and the LFP proxy
  w_GS·G − w_CS·E.
  - **Fit parameters:** scales on the 6 weights, C and Str; noise SD and τ; output scale; τ_S and τ_G
    scales.
  - **Fitting procedure:** the same robust fit, `fit_spec` in `meanfield_fit.py`. Degenerate candidates
    (flat or non-finite signals) score as failed.
  - **The Holgado model keeps its roles:** step 1.5a validation (Fig 2E, gates passed) and the fast
    surrogate for Phase 5 tuning.
- **Development test** (both development sets, 10 targets; fitted vs unfitted):
  - Seeds 200–204: 1.13/6.47, 1.03/4.75, 0.79/5.18, 0.56/3.70, 1.05/6.73.
  - Seeds 210–214: 0.90/6.01, 0.63/5.04, 0.83/6.86, 1.91/8.42, 0.91/4.74.
  - Ratios 0.12–0.23 on every target; 6 of 10 within 25% / 3 Hz.
- **Pre-specified for Phase 5/7.** Before any controller is trained, the DBS gain of the Pavlides model is
  calibrated on the development patients so that continuous 130 Hz DBS at 300 µA/cm² gives the same
  mean 7–35 Hz suppression as in the spiking model. The rule is the same as for the Holgado model.
- **Fourth official run:** the same targets (seeds 910–914) and the same F3a/F3b/F3c definitions.
