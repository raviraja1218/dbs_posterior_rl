# Change log

## 2026-12-03 — Phase 0, step 0.4 disk target (before any simulation)
- Plan target: >=100 GB free. Measured: WSL vhdx (distro "Ubuntu", 24.04) lives on C:, host C: has 71 GB free.
- Change: step 0.4 target set to ">=70 GB free on the host drive holding the WSL disk".
- Reason: estimated total project data < 15 GB when the bank stores only 1 kHz LFP + features + parameters (300k x 5 s x 1 kHz x 4 B = 6 GB).
- Compensating rules (pre-registered): simulation bank <= 40 GB; no spike trains or membrane voltages in the bank; `df -h /mnt/c` checked at every phase lock.

## 2026-12-03 — Phase 1, step 1.0 decisions (made before any Phase 1 simulation)
Source: Kumaravelu et al. 2016 (PMC4975943) and the authors' code, ModelDB 206232, commit 0addcc04.
Details: results/phase1/logs/source_notes.md.

- **D1, step 1.1 reference.** The paper shows no frequency–current curves. The reference is therefore
  the authors' published code, ported line by line to NumPy float64 with constants hard-coded
  independently of the config (`src/dbsrl/simulator/reference_np.py`). The step 1.1 target now reads
  "JAX cells match the authors' code within 10%". It is made operational as follows:
  - for each condition, the mean absolute relative error over current levels where the reference rate
    is at least 5 Hz must be ≤ 0.10, and the rheobase must agree within one level;
  - protocol: isolated cells, extra current from −2 to 20 µA/cm² in steps of 1, a 2.5 s run with
    spikes counted over the last 2 s;
  - the striatal cell is tested in both the healthy and the PD state.

  Firing patterns are a network property in the paper (Fig 7), so they are checked in step 1.2.
  Brian2 in step 1.4 remains the independent cross-check.
- **D2, validation band.** The source reports about 9 Hz alpha in STN and GPi, and about 20 Hz beta in
  cortex and BG, measured over 7–35 Hz. The step 1.2 and 1.3 gates (PD/healthy power ratio,
  "peak only in PD", DBS suppression) are therefore evaluated in the source's **7–35 Hz** band,
  because their purpose is to reproduce the published model. The pre-registered features
  (Phases 3 onward) keep the 13–30 Hz beta band.
- **D3, integration.** Forward Euler at dt = 0.01 ms, as in the source, instead of the Report's
  exponential Euler. Accuracy is checked in step 1.4.
- **D4, DBS waveform.** Monophasic, 300 µA/cm², 0.3 ms, as in the source. A biphasic pulse is an
  optional later variant, not used for validation.
- **D5, firing-rate ranges for step 1.2.** The paper gives rates only graphically (Fig 6). The
  reference ranges are the mean ± 50% of the authors' model run as a float64 reference network
  (10 seeds × 10 s per state). The direction of change stated in the paper text is required as well:
  STN, GPi and striatum rise in PD; GPe falls; every BG population stays below 40 spikes/s.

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
