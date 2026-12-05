# Phase 5 gate report: control environment and classical baselines

Generated 2026-12-05 14:38 UTC at commit `ab2a86a7ca4a`. Frozen at the lock; never edited.

| Target | Result | Measured |
|---|---|---|
| 5.1 mean-field environment: same seed identical; no crash in 1,000 random episodes | PASS | 1024 episodes, 0 crashes, 0 failed; continuous/none Pb 0.323 |
| 5.1b Pavlides DBS gain calibrated on dev patients (first run) | FAIL | C1 fits complete False, C3 within 5 points False (coarse gain 0.792) |
| 5.1b remedy (fit failures listed, refined gain search) | PASS | gain 0.7396; difference 0.7 points; 2 fit failures; 48 patients |
| 5.2 spiking environment: same tests; >= 20 env-steps/s | PASS | best 641 steps/s; 0 process crashes |
| 5.3 four classical controllers on all 50 dev patients; tuning written down | PASS | 186 settings (3 rounds); continuous A 0.15; single p_hi 10, A 0.15; dual (5,15); PI p_hi 10 |
| 5.4 round 1, PREREGISTRATION row (re-judged) | FAIL | single 31.4 points below, less energy True; dual 26.5 points below, less energy False |
| 5.4 round 2 (thresholds extended), PREREGISTRATION row | FAIL | single 20.5 points below, less energy True; dual 19.6 points below, less energy True |
| 5.4 diagnosis [descriptive] | PASS | clean vs device reduction 57.6% / 51.6%; noise floor 0.09; recovery after switch-off 3 steps |
| 5.5 reward weights not degenerate; reward frozen | PASS | lambda 0.25: best continuous {'A': 0.2}; lambda 0.5: best continuous {'A': 0.15}; lambda 1.0: best continuous {'A': 0.15} |
| Forward F1: tiny TD3 beats random actions (mean-field, 10,000 steps) | PASS | agent -52.6 vs random -78.5 (p 2.3e-10) |
| Forward F2: environment from posterior samples and from a test summary | PASS | {'envs': 40, 'failed': 0, 'finite': True}; {'test_patient': 'P003', 'obs_dim': 33, 'failed': 0, 'finite': True} |
| Forward F3: seal unchanged | PASS | 2 files |

## Gate (Execution Plan)

| Item | Result |
|---|---|
| environment tested on both models (5.1, 5.2) | PASS |
| baselines reproduce known behaviour (5.4) | PARTLY (FAIL on record; see deviation 3) |
| reward frozen (5.5) | PASS |
| forward checks | PASS |

**Gate: PASS WITH RECORDED DEVIATION (5.4)**

## Failures and deviations on record (results/CHANGE_LOG.md)

1. 5.1b: first run FAILED (2 fit failures, targets without a beta peak; coarse grid 5.7 points off). Remedy: fit failures listed and excluded; refined search -> gain 0.7396 (0.7 points).
2. 5.3: the first in-process attempt segfaulted (jaxlib/WSL); fixed with one batch per subprocess. The tuning grid was extended twice because optima sat at grid edges (continuous amplitude; adaptive thresholds). Both extensions were decided after seeing results and can only strengthen the baselines (conservative for H2).
3. 5.4 FAILED twice under the PREREGISTRATION row (aDBS uses less energy but suppresses beta ~20 points less than continuous DBS: single 20.5, dual 19.6). The first 5.4 script used its own 'comparable' rule; it was re-judged under the row (same verdict). Cause: the controllers are tuned to the energy-priced reward, and in this model beta recovers within ~300 ms of stimulation stopping while bursts > 400 ms are rare, so intermittent stimulation loses suppression roughly in proportion to time off. Reported as a model finding; the reward was not changed; Phase 5 locked with this deviation (author's instruction).
4. Step 4.4 statistic: PREREGISTRATION H1 uses the mean shrinkage over patients (> 0.5); 4.4 used the median. Recomputed on the locked posteriors (results/corrections/h1_prereg_statistic.json): same 3/10 identifiable.

## Frozen outputs

- `configs/phase5_reward.yaml` (reward, weights, normalization, timing, observation), `configs/phase5_baselines.yaml`, `configs/phase5_pavlides_dbs.yaml`.
- `src/dbsrl/control/` (environments, device stream, observation, reward, baselines); `src/dbsrl/rl/td3.py` (checksummed).
- Tables: `baseline_tuning.csv` (Table S3), `baseline_dev_scores.csv`, `baseline_dev_scores_r2.csv`; Fig 4 traces `baseline_traces_r2.pdf` (round-1 version kept).
