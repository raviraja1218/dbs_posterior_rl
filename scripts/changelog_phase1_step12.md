
## 2026-12-03 — Phase 1, step 1.2 gate definitions (written before the official step 1.2 run)
These make the PREREGISTRATION §4 step 1.2 targets and D2/D5 operational. Seeds 100–109, 10 s per run,
first 1 s discarded, signal = STN LFP proxy (summed STN synaptic current, 1 kHz).
- G1: each of the 8 populations has a mean rate within the reference mean ± 50%. For populations with
  reference mean < 1 spike/s, the requirement is |JAX − reference| ≤ 0.5 spike/s instead.
- G2: in PD vs healthy, STN, GPi and striatum D2 rise and GPe falls.
- G4: 7–35 Hz power of the LFP proxy, PD/healthy, ratio of the means over seeds ≥ 2.
- G5 ("oscillation peak only in PD"): FOOOF settings 2–100 Hz, peak width 1–8 Hz, minimum height 0.2,
  at most 4 peaks. A peak centred in 7–35 Hz must appear in ≥ 8/10 PD seeds and ≤ 2/10 healthy seeds.

Clarifications and changes, disclosed with the reason (they follow development runs on my side,
using the same code and seeds, before the official run):
- 1.2-C1: "below 40 spikes/s" means the population mean over runs, as in the paper's wording ("mean rate").
- 1.2-C2: "striatum rises in PD" refers to the indirect-pathway (D2) cells. In the source, the cortical
  drive to D1 cells falls with dopamine loss by design, so D1 cells are not expected to rise.
- 1.2-C3: the "basal ganglia < 40 spikes/s" check (my addition from the paper text, not pre-registered)
  is reported descriptively, not as a gate. The float64 transcription of the authors' own code gives a
  healthy GPe mean of about 40.5 spikes/s, so the paper's statement is approximate for its own model.
  Agreement with the published model is tested by G1.
