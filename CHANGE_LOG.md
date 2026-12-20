
## 2026-12-20 — Phase 8, steps 8.2 + 8.3 definitions (written before the run; no real feature or posterior seen)
- 8.2 verify: 20 patients, both MedOff and MedOn, 2,000 Hz, 8 or 16 LFP channels, rest >= 60 s; SHA-256 of every .npz.
- Leads: A = EEG001-008, B = EEG033-040; a lead is used only when all 8 contacts are present.
- Bipolar: 7 adjacent pairs per lead; per hemisphere the pair with the highest 13-30 Hz power in MedOff, same pair in MedOn.
- Filtering: 1 Hz high-pass (4th-order Butterworth, zero phase); notch 50/100/150 Hz (Q 30); resample 2,000 -> 1,000 Hz (polyphase).
- Artifacts: robust z (median, 1.4826*MAD); a 4 s window with any |z| > 6 is rejected; first 15 clean 4 s windows = 60 s.
  A hemisphere-state with < 15 clean windows is excluded; a hemisphere enters 8.5 only if both states remain.
- Scale: one global factor k for all recordings, fixed before any posterior:
  log10 k^2 = median over dev patients of mean(dev_L_off) - median over real MedOff of mean(unscaled log spectrum).
- Features: locked Phase 3 pipeline (log_spectrum = NPE input, six features + FOOOF R2, band-power features).
- OOD flag: share of the 100 spectrum bins outside the dev cohort's per-bin [min, max] (reported, not used to exclude).
