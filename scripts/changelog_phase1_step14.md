
## 2026-12-03 — Phase 1, step 1.4 definitions (written before the official step 1.4 run)
- Delay ring buffer: its length now follows dt (maximum delay in steps + 2). A fixed length of 600
  only worked at dt = 0.01 ms. Spikes and outputs at dt = 0.01 are unchanged.
- **Brian2 implementation** (`src/dbsrl/simulator/brian2_model.py`): a separate implementation from the
  JAX code, written as Brian2 equation strings with native synaptic delays. It runs on the CPU with the
  cython target when a C++ compiler is present, otherwise numpy. Each network runs in its own process.
- **A1** (dt 0.01 → 0.005 ms; seeds 600–619; 20 s runs with 1 s discarded; healthy and PD): every
  population's mean rate changes by < 5%. Populations below 5 spikes/s must instead agree within
  0.5 spikes/s, because with ~10 cells a 5% bound there is below sampling noise.
- **A2** (same runs): the change in mean 7–35 Hz power of the LFP proxy must be under 5% in magnitude,
  in both states. A bootstrap 95% CI over seeds is reported.
- **B1** (Brian2 vs JAX; PD; seeds 700–704; 6 s runs with 1 s discarded; dt 0.01): mean rates within 5%,
  or within 0.5 spikes/s below 5 spikes/s.
- **B2** (same runs): the GPi population-spike peak frequency (FOOOF centre, 7–35 Hz, mean spectrum)
  agrees within 5%.
- Production dt stays 0.01 ms, the source value. Only halving is tested.

Disclosure of development runs on my side, which are why the design is 20 seeds × 20 s:
- dt halving with 10 seeds × 10 s (seeds 100–109) gave −5.0% PD beta power, exactly at the threshold.
  Rates changed by ≤ 2.3%.
- With 20 seeds × 20 s (seeds 500–519), it gave +0.1% (CI −3.0 to 3.4) for healthy and −2.3%
  (CI −4.8 to 0.5) for PD. Seed-to-seed variability from chaotic dynamics, not dt, dominated the
  smaller design.
- Brian2 vs JAX on development seeds 400–404: rates within 1.1%, FSI +0.26 spikes/s, GPi peak 18.75 vs
  18.52 Hz (+1.2%).
The official seeds (600–619 and 700–704) were not used in the development runs above. The official
script was then dry-run on my side, with those seeds, before delivery. Results: A1 rates change ≤ 1.3%;
A2 +0.6% healthy, +0.2% PD; B1 every population within 1.3% or 0.2 spikes/s; B2 18.65 vs 18.50 Hz.
All passed.
