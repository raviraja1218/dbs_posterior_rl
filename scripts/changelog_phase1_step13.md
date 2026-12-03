
## 2026-12-03 — Phase 1, step 1.3: recording model corrections and gate definitions
Simulator version 1.0.0 → **1.1.0**. Spikes are unchanged; only the LFP proxy output changed.

- **1.3-E1, anti-aliasing (implementation correction).** The Report specifies that the STN LFP proxy is
  "low-pass filtered and downsampled to 1 kHz". Versions up to 1.0.0 averaged each millisecond instead,
  a weak filter. The proxy now passes through a 4-stage first-order low-pass at 200 Hz, computed at the
  integration step, and is sampled at the end of each ms (configs/phase1_sim.yaml `recording`).
- **1.3-E2, fixed driving force (recording-model definition, decided after development runs; disclosed).**
  The proxy is the summed GPe→STN and CTX→STN synaptic current, with the driving force held at
  V_ref = −60 mV (STN leak reversal) instead of the instantaneous STN membrane potential.

  Reason: in development runs (seeds 200–204, PD), the membrane-potential version kept about 90% of its
  7–35 Hz power under 130 Hz DBS (−10.5%), although the beta power of every population's spiking fell
  by 70–87% (GPi −83%, GPe −70%, cortex −79%). The source model applies DBS as an intracellular current
  that depolarises STN cells and inflates the driving force. In patients, DBS is extracellular and STN
  LFP beta is suppressed (Kühn et al. 2008). With the fixed driving force, the development runs gave:
  130 Hz −67%, 20 Hz −16%, PD/healthy 7–35 Hz ratio 14.7.

  Step 1.2 is re-run with version 1.1.0. Spikes and firing rates are identical; G4 and G5 are recomputed.
  The earlier step 1.2 results (version 1.0.0) remain in Git history.
- **Device layer** (`src/dbsrl/simulator/recording.py`, config `device`). Noise is absolute, expressed as
  multiples of sigma_ref = 12 (the median SD of the clean PD proxy, development seeds 200–204):
  1/f noise 0.5, white noise 0.1, 50 Hz line noise 0.2, stimulation artifact 3.0 with τ = 2 ms, 60 s limit.
  The band-power-only variant streams 13–30 Hz power from 1 s windows at 2 Hz.

### Step 1.3 gates
Setup: PD state; fresh seeds 300–304, not used in development; 10 s runs with the first 1 s discarded;
monophasic pulses of 300 µA/cm² and 0.3 ms; frequency sweep 0, 20, 40, 60, 80, 100, 130, 160, 180 Hz.
- G1: mean over seeds of the per-seed change in 7–35 Hz power of the clean LFP proxy at 130 Hz ≤ −50%.
- G2: the same change at 20 Hz > −20%.
- G3: on device recordings without DBS, FOOOF (settings as in step 1.2) gives an aperiodic exponent > 0
  and a peak centred in 7–35 Hz in ≥ 4/5 seeds.

Descriptive: the change in GPi population-spike power (the source's measure) across the sweep, and the
band-power stream. Disclosure: the official script was dry-run on my side before delivery and gave
G1 −70.6%, G2 −19.2% and G3 5/5.
