# Pre-registration: Posterior-conditioned closed-loop DBS

Author: Ravi Raja. Committed under Git tag `prereg` before any simulation was run.
All thresholds below are fixed. Any later change is written to `results/CHANGE_LOG.md`
with a reason and never made to improve a result. [D] = default chosen in Phase 0.

## 1. Features (decision for H1, steps 1.5, 3.1, 8.3)
Six features per recording: (1) beta peak power, (2) beta peak frequency, (3) aperiodic
exponent, (4) aperiodic offset, all from FOOOF (`fooof` 1.1.1, 1-100 Hz fit) [D];
(5) beta-burst rate and (6) mean beta-burst duration, using the 75th-percentile amplitude
threshold of Tinkhauser et al. 2017. "Same five features" in the plan reads as "same six features".

## 2. Hypotheses
- H1 Identifiability: from the six features, NPE gives calibrated posteriors (Sec. 4, step 3.5).
  STN-GPe coupling, cortical drive to STN and dopamine loss have posterior shrinkage > 0.5;
  several intrinsic parameters stay below 0.5. Shrinkage = 1 - var_posterior / var_prior,
  averaged over patients. Classified on dev (step 4.4), confirmed on test (step 7.1).
- H2 Control: on the 150 test patients, posterior-conditioned RL has a higher primary
  endpoint than continuous 130 Hz DBS, single-threshold aDBS, dual-threshold aDBS, PI control,
  nominal RL and posterior-randomized RL, and is not worse than prior-randomized RL.
  Primary endpoint: per-patient mean episode return under the frozen reward (Sec. 5), mean of 20 episodes.
  "Not worse" [D]: lower 95% bootstrap CI bound of the paired median difference > -5% of the
  absolute median return of continuous DBS.
- H3 Control-relevant subspace: control-relevant = total-order Sobol index S_T >= 0.1 for the
  posterior-conditioned policy's return [D]. H3 holds if <= 4 parameters are control-relevant
  and the control-relevant set differs from the identifiable set (overlap is partial, not complete).
- H4 Robustness: drop = return in spiking world - return in fitted mean-field world, per test patient.
  H4 holds if posterior-conditioned RL has a smaller drop than nominal RL (paired Wilcoxon, alpha 0.05).
  Prior- and posterior-randomized RL drops are reported descriptively.
Every hypothesis is reported whether it holds or not.

## 3. Test-set sealing
True parameters of the 150 test patients are written in step 2.3 to `data/p2_cohort/test_SEALED/`
with a SHA-256 checksum, and are not opened before step 7.1. Opening time and checksum are logged.
No choice in Phases 3-6 uses test truths. After step 7.1 nothing in Phases 3-6 changes.

## 4. Gate thresholds
| Step | Threshold |
|---|---|
| 1.1 | Firing patterns and f-I curves within 10% of Kumaravelu et al. 2016 |
| 1.2 | Firing rates within published mean +/- 50% per population per state [D], ranges transcribed from Kumaravelu 2016 into configs/phase1_sim.yaml before the first network run; beta band power ratio PD/healthy >= 2 [D]; beta peak (13-30 Hz) only in PD state |
| 1.3 | 130 Hz DBS lowers beta power >= 50% vs no stimulation [D]; 20 Hz DBS lowers it < 20% [D]; recordings show 1/f background and beta peak |
| 1.4 | < 5% change in rates and beta power when dt halved; JAX vs Brian2 within 5% on rates and peak frequency |
| 1.5 | Mean-field model shows beta under dopamine loss; 100,000 spiking runs of 3-5 s in <= 48 h |
| P1 fwd | >= 90% of 100 prior samples run without NaN/blow-up; amplitude changes every 100 ms run cleanly |
| 2.2 | 0 NaN/inf; >= 90% of runs with rates in the 1.2 ranges; >= 30% show a beta peak [D]; the 5-95% envelope of prior predictive spectra contains the healthy and PD reference spectra of 1.2 [D] |
| 2.4 | Validity rate within 2 percentage points of the pilot at 1k, 10k and full size; bank <= 40 GB; LFP at 1 kHz + features + parameters only |
| 2.5 | 100% of files carry simulator hash, seed, config; 0 duplicate seeds |
| 3.1 | All unit tests pass; peak frequency recovered within 1 Hz and exponent within 0.1 on test signals [D] |
| 3.2 | 0 missing values; FOOOF R^2 >= 0.90 [D] for >= 95% of items; each feature correlates with >= 1 parameter (abs Spearman >= 0.1) [D] |
| 3.4 | Estimator chosen by held-out bank log-probability only |
| 3.5 | SBC: 1,000 held-out items, 20 rank bins per parameter, <= 1 bin outside the 99% binomial band [D]; coverage at nominal 50% and 90% >= nominal - 0.05 [D] |
| 4.3 | Median log-spectral distance (1-100 Hz) of posterior predictive vs recording < 50% of the median distance between different dev patients [D] |
| 4.4 | Identifiable = shrinkage > 0.5 |
| 5.1 | Same seed -> identical episode; no crash in 1,000 random episodes |
| 5.2 | Spiking environment >= 20 env-steps/s aggregate [D] (5 M steps within 3 days) |
| 5.4 | Continuous DBS suppresses beta; threshold aDBS uses less energy with beta reduction within 10 points of continuous DBS [D] |

## 5. Reward and control settings
r_t = -P_beta_norm(t) - lambda * E_norm(t) - mu * |a_t - a_(t-1)|, with P_beta normalized by the
patient's no-stimulation beta power and E by continuous 130 Hz DBS energy [D].
Main lambda = 0.5, mu = 0.1 [D]; ablation lambda values {0.25, 0.5, 1.0} [D]. Step 5.5 only
confirms on dev patients that these weights do not produce degenerate policies (always off or
always maximum); if they do, the change and reason go to CHANGE_LOG before Phase 6.
Control step 100 ms. Training episode 10 s (100 steps), evaluation episode 30 s (300 steps) [D].
Classical controller thresholds and PI gains tuned on the 50 dev patients only (step 5.3).

## 6. RL
Algorithm: TD3 implemented in PyTorch, 2-3 layer MLP, 256 units. SAC only if TD3 fails the
step 6.1 pilot; the choice is made on the mean-field environment and recorded [D].
3 seeds per policy. Checkpoint every 15-30 min; final checkpoint = highest mean return over the
50 dev patients x 5 episodes [D] (step 6.5). Hyperparameters tuned only on the mean-field environment.

## 7. Statistics (Phase 7)
- Unit of analysis: one value per test patient, averaged over 20 episodes and 3 seeds.
- H2: two-sided paired Wilcoxon signed-rank, posterior-conditioned RL vs each of the 7 other
  controllers; Holm correction over these 7; alpha = 0.05.
- Mixed-effects model: endpoint ~ controller + (1 | patient) (statsmodels MixedLM).
- 95% percentile bootstrap CIs, 10,000 resamples over patients [D].
- Effect size: matched-pairs rank-biserial correlation [D].
- Secondary metrics reported descriptively: beta reduction, fraction of bursts > 400 ms,
  energy relative to continuous DBS, thalamic relay error index, action smoothness, safety-limit hits.
- Sobol (H3): SALib Saltelli sampling, total-order indices with bootstrap CIs.

## 8. Environment and storage decisions
Python 3.10 (Conda env `dbsrl`), so JAX 0.6.2, NumPy 2.2.6, SciPy 1.15.3, zarr 2.18.3 (v2 API).
fooof 1.1.1 chosen over specparam 2.0.0rc7 (stable release, matches Donoghue et al. 2020).
Storage: see CHANGE_LOG 2026-12-03. Bank <= 40 GB, no spikes stored, host-drive space checked at each lock.
