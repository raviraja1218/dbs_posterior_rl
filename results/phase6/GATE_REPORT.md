# Phase 6 gate report: RL controller training

Generated 2026-12-09 12:48 UTC at commit `68c608059284`. Frozen at the lock; never edited.

| Target | Result | Measured |
|---|---|---|
| 6.1 TD3 pilot on mean-field: rises and plateaus in 3 seeds, beats random and continuous | PASS | setting 8; random -79.0, continuous -102.5; budget 250,000 |
| 6.2 nominal RL converges in all 3 seeds | FAIL | last-3 means -158.9* / -158.3* / -158.6* vs continuous -153.9 (* not converged, 5 M cap) |
| 6.2b plan's RL checks (reward scale, observations, action limits, episode length) [diagnostic] | PASS | flags none; NO FAULT: tuned continuous DBS is close to optimal for the pre-registered reward (finding); resume runs unchanged |
| 6.2c personalisation headroom [supplementary] | PASS | gain -1.83 (-1.2 %), p 0.49 |
| 6.3 prior-randomised RL converges in all 3 seeds | FAIL | last-3 means -167.0* / -160.1* / -160.0* vs continuous -153.9 |
| 6.4 posterior-conditioned RL converges in all 3 seeds | PASS | last-3 means -153.7 / -153.9 / -153.5 vs continuous -153.9 |
| 6.4 main policy beats nominal RL on dev | PASS | dev scores -155.2 vs -156.1; paired median +0.86, better in 27/50 |
| 6.4b posterior-randomised RL (10 patients) converges | FAIL | converged [1, 0, 0] of 10 per seed; Phase 7 budget 50,000 (plan rule), cost 34 h |
| 6.5 one frozen checkpoint per policy and seed; dev scores table complete | PASS | 39 frozen policies |
| Forward F1: every frozen policy runs on a test patient's summary (fresh process) | PASS | 39 policies, test patient P003 |
| Forward F2: frozen files unchanged since selection | PASS | 39 files |
| Forward F3: seal unchanged | PASS | 2 files |

## Dev scores (step 6.5, new seeds; 50 dev patients x 5 x 30 s; RL pooled over 3 seeds)

| Controller | Return | Beta reduction | Energy / continuous | Mean abs. change | Safety hits | Failed |
|---|---|---|---|---|---|---|
| none | -310.1 | 0.0% | 0.00 | 0.000 | 0 | 0 |
| continuous | -154.4 | 52.7% | 1.00 | 0.000 | 0 | 0 |
| single | -217.7 | 30.7% | 0.46 | 0.034 | 0 | 0 |
| dual | -213.9 | 32.1% | 0.82 | 0.030 | 0 | 0 |
| pi | -219.1 | 31.1% | 1.04 | 0.047 | 0 | 0 |
| nominal | -156.1 | 52.3% | 1.35 | 0.025 | 0 | 0 |
| prior_rand | -156.9 | 52.5% | 1.77 | 0.032 | 0 | 0 |
| post_rand | -174.8 | 46.9% | 2.57 | 0.049 | 0 | 0 |
| post_cond | -155.2 | 52.3% | 0.91 | 0.004 | 0 | 0 |

Posterior-conditioned minus each (paired per patient, descriptive): continuous +0.75 (26/50); single +66.53 (50/50); dual +60.89 (49/50); pi +65.88 (50/50); nominal +0.86 (27/50); prior_rand +0.28 (28/50); post_rand -1.68 (4/10)

## Gate (Execution Plan)

| Item | Result |
|---|---|
| all four policies frozen | PASS |
| selection made without test data (dev evaluations only; test touched as summary in F1 only; seal unchanged) | PASS |
| seeds and configs logged | PASS |
| forward checks | PASS |

**Gate: PASS WITH RECORDED DEVIATIONS**

## Failures and deviations on record (results/CHANGE_LOG.md)

1. 6.2 nominal and 6.3 prior-randomised RL did not converge (5 M cap, all seeds): stable, but never above continuous DBS. 6.2b found no fault; 6.2c found no personalisation headroom for a fixed amplitude. Finding: beta suppression saturates at 15 % amplitude in this model, so tuned continuous DBS is close to optimal for the pre-registered reward.
2. 6.4 posterior-conditioned RL converged in all seeds, but its margin over continuous DBS is < 0.3 % (effective tie).
3. 6.4b posterior-randomised RL: few patients converged. It was trained with a fixed 250,000-transition budget instead of the plan's 95 %-of-final-return rule (found at 6.5); the rule was applied at 6.5 to set the Phase 7 budget. Batch 10 x 25 instead of 16 x 32 (10 patients).
4. Seed overlap (diagnostic only): the 6.2b C5 networks equal nominal seed 2001's first training networks; no official evaluation shares seeds with training.
5. A laptop restart during 6.4b: no state lost (checked); seed 2002 ran afterwards.

## Frozen outputs

- `results/phase6/models/{nominal,prior_rand,post_cond}/seed*/final.pt`, `post_rand/seed*/<patient>/final.pt` (checksums in `tables/checkpoint_selection.csv`); all checkpoints kept.
- `configs/phase6_td3.yaml`; tables `hyperparams.csv` (Table S3), `checkpoint_selection.csv`, `dev_scores_all.csv`; figures `pilot_learning_curves`, `learning_*` (Fig S7), `dev_scores`.
- Training state (replay buffers) in `data/p6_runs/` (read-only, checksummed).
