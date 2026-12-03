# Step 1.0: source material and findings (2026-12-03)

## Sources
| Source | Identifier | Fingerprint |
|---|---|---|
| Paper | Kumaravelu, Brocker & Grill 2016, J Comput Neurosci 40:207-229, doi:10.1007/s10827-016-0593-9 | Open author manuscript: PMC4975943 |
| Authors' code | ModelDB 206232 (MATLAB), GitHub mirror ModelDBRepository/206232 | commit 0addcc04d7e6f16213a937591e4d2952e3a911ed (2016-12-12) |
| Code file | simulate_network_model.m | sha256 b436bc18b06ae2940be54a9e6a9b2e535b6863fb9962bc32cd00165c553a2d49 |

Local copy: `~/Research/refs/modeldb_206232/`. It is not committed to this repository.

## Facts taken from the source, which shape Phase 1
1. **Integration.** Forward Euler at dt = 0.01 ms; 10 neurons per population. The paper reports that peak frequencies stay the same at dt = 0.005 and 0.025 ms.
2. **No noise input.** Variability comes only from:
   - random initial voltages
   - random connectivity: 15 random permutations, plus sparse STN→GPe (2 of 10 cells) and STN→GPi (5 of 10 cells) projections
   - random per-cell conductances: CTX→STN, GPe→GPe, CTX→D1
3. **Dopamine loss** enters in three places, each linear in `pd`:
   - striatal M-current: 2.6 → 1.5
   - CTX→D1 conductance: 0.07 → 0.026
   - GPe→GPe scale: 0.25 → 1

   So a continuous `pd` in [0, 1] is a natural cohort parameter.
4. **DBS** is a monophasic 300 µA/cm², 0.3 ms pulse delivered intracellularly to all STN cells.
   - Paper results: below 40 Hz has no effect; suppression grows from 50 to 130 Hz and saturates above 150 Hz.
   - 10 Hz slightly increases GPi oscillations.
   - 20 Hz was not tested in this model.
5. **Oscillation analysis** in the paper: multitaper spectra of GPi spike times, with power integrated over **7–35 Hz**. In the Parkinsonian state the paper reports about 20 Hz beta in cortex and basal ganglia, and about **9 Hz alpha in STN and GPi**.
6. **Single-cell validation.** The paper shows **no frequency–current curves**. It validates with cortex-evoked PSTHs (Figs 2–5), firing rates (Fig 6) and firing patterns (Fig 7). Fig 6 reports firing rates only graphically, as means ± SEM over 10 ten-second simulations.

## Differences between paper tables and code
Listed in `configs/phase1_sim.yaml` under `discrepancies`. The code values are used throughout.

## Decisions taken
D1-D5 were taken on 2026-12-03, before any Phase 1 simulation. They are recorded in results/CHANGE_LOG.md.
