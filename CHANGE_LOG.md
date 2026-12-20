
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

## 2026-12-20 — Phase 8 step 8.3 result and step 8.4 definitions (written before 8.4 runs)
- 8.2 PASS (20 patients, both states, 2 kHz, 40 files checksummed). 8.3 PASS: 22 hemispheres usable in both states,
  0 exclusions, log10 k^2 = +12.96. Noted: group-median beta peak power MedOff 0.666 vs MedOn 0.686 (no group-level drop).
- 8.4 posteriors: npe_final.pt, no retraining; 1,000 samples per hemisphere x state (torch seed 4000); mean and log-SD
  in unit space as Phase 4. Samples outside the prior counted. OOD flag (reported only): > 10% of spectrum bins outside dev range.
- 8.4 PPC = step 4.3 procedure unchanged, MedOff: 50 posterior samples per hemisphere (numpy seed 4001), 50 prior draws
  (seed 4002); 61 s, 1 s burn, noise on; network seed 70,000,000+k, device 70,100,000+k, key 70,200,000+job; jobs <= 500.
  LSD = RMS log10 difference over 100 bins; limit = 50% of the dev between-patient median (asserted equal to Phase 4's).
- Target (plan): posteriors for every usable hemisphere, both states; distances reported. The limit comparison is a result, not a gate item.

## 2026-12-20 — Step 8.4 amendment (run 1 crashed during sampling; no posterior or PPC result produced)
- Run 1: sbi rejection sampling accepted ~0% for at least one real hemisphere and grew its batch until CUDA OOM.
  Finding: on real spectra the locked estimator places almost all mass outside the prior box for some hemispheres.
- Fix (same estimator, same distribution): explicit rejection sampling — draw 10,000 per chunk from each ensemble member
  (reject_outside_prior=False), keep samples inside the unit box, until 200 per member; budget 20 chunks (200,000 draws).
  Acceptance rate recorded per hemisphere x state.
- If the budget ends with < 200 accepted for a member (acceptance < 0.1%): that member's first 200 raw samples are
  projected (clipped) onto the box; status "projected_to_prior_box", reported. Such hemispheres stay in 8.5 (plan: OOD
  is flagged, not excluded); 8.5 adds a sensitivity test without them.

## 2026-12-20 — Step 8.5 result; Phase 8 forward-check definitions (written before they run)
- 8.5 PASS (verdict, effect size, CI recorded). Primary (22 hemispheres), median d = On - Off [95% CI], Holm p, r:
  g_stn_gpe -0.004 [-0.023, +0.013] 1 -0.16; g_gpe_stn +0.001 [-0.049, +0.029] 1 -0.06; pd +0.005 [-0.022, +0.014] 1 +0.04.
  Per patient (n 20) and projected excluded (n 15): all Holm p >= 0.83. Expected direction (pd lower in MedOn): NOT confirmed.
- Forward checks (Phase 8 feeds only Phase 9):
  F1 every planned output present and complete (inventory 40, real_features 44, posterior summaries 44, real_ppc 22,
     off_on_shift 9, per-hemisphere 22, exclusions, 3 figures pdf+png, real_posteriors.npz);
  F2 Results numbers copied unchanged from metrics/*.json to tables/phase8_summary_numbers.csv;
  F3 locked tools only: verify_locked(0..7) passes and tree clean;
  F4 no .zip/.fif/.part left in data/p8_openneuro_ds004998; deleted .fif files listed with SHA-256 (tables/deleted_source_files.csv).
- Gate: all five steps done with locked tools only (plan). PPC above limit and no medication shift are findings, not gate items.

## 2026-12-20 — Phase 8 LOCKED (tag phase8-locked, 4b47b23); Phase 9 order and repository decision (user)
- Phase 9 order: 9.1 final figures -> 9.2 code, results and figures to GitHub -> 9.3 tables -> 9.4 reproducibility
  -> 9.5 manuscript (last) -> 9.6 audit, lock, final push.
- Repository https://github.com/raviraja1218/dbs_posterior_rl created PUBLIC by the user (plan: public at submission).
  Deviation on record. Before the first push: nothing under data/ tracked (OpenNeuro, raw simulations, sealed truth stay
  local), secret scan of files and history empty, no file >= 100 MB. Zenodo DOI still minted only at submission.
- Cosmetic: p8_lock.sh printed two Phase 7 progress labels (sed copy); the checks run were Phase 8's (logs/p8_fwd.log).

## 2026-12-20 — Step 9.1 definitions (figures)
- One module per figure in src/dbsrl/plotting/; each calls verify_locked for the phases it reads and reads only locked
  files (results/phaseN; data/ files only if their SHA-256 matches results/phaseN/data_checksums.sha256). No new
  statistics in figures: all medians, CIs and p-values come from locked tables/JSON. Every source is logged with its
  SHA-256 in results/phase9/logs/figures_log.{json,txt}.
- Style: Arial, or the metric-compatible Liberation Sans; 6-9 pt; Okabe-Ito palette, one fixed colour per controller;
  widths 5.2/7.5 in, height <= 8.75 in (asserted); TIFF LZW 600 dpi + PDF (+ PNG preview).
- Batch 1: Fig 3, 4, 5, 6, S6, S8. Batch 2: Fig 1, Fig 2, S1-S5, S7, and the Fig 4 example traces.

## 2026-12-20 — Step 9.1 batch 2 (Fig 1, Fig 2, S1-S5, S7, Fig 4 traces)
- Fig 2 reads data/p1_validation_runs/p1_2_jax_{healthy,pd}.npz. Phase 1 predates data checksums, so these two files are
  unlisted; their SHA-256 is recorded in figures_log and flagged "unlisted". All other data files must match a lock listing.
- Fig 2 panel C overlays the mean-field DBS sweep on the spiking sweep (the plan's "mean-field vs spiking" panel);
  panel E = Brian2 cross-check. Spectra use the locked pipeline's log_spectrum.
- Fig 4 D-E example traces: data/p5_sanity_r2 (tuned baselines, dev patient index 0, episode 0). No per-step RL traces
  were saved, and none are re-simulated (hard rule).
- S1: f-I MARE and rheobase from neuron_check.json (no f-I curve arrays are stored). S4: dev patients in the prior's unit
  space (Prior.to_unit) + bank validity by stage.

## 2026-12-20 — Step 9.1 visual check on real data; step 9.2 definitions
- All 14 figures checked by eye on the real data. Fixed: Fig 3E legend placement; Fig 4 D-E shown as a 10 s window with
  no DBS, continuous and single-threshold aDBS (5 overlapping traces were unreadable); Fig 5 label placement; S8 labels.
  No data or statistic changed.
- 9.2 pre-push check (scripts/p9_2_repo_check.py): R1 no tracked file >= 100 MB; R2 nothing under data/ tracked;
  R3 secret scan of every text object in the full history + tracked .env/credential files, must be empty;
  R4 all 9 lock tags. Push main + tags; PASS = remote main hash equals local and 9/9 lock tags on the remote.
- Added: LICENSE (MIT, code), .gitignore (data/, caches), short README. Results/figures CC BY 4.0 (Zenodo at submission).

## 2026-12-20 — Step 9.2 pre-push check, run 1: FAIL (false positive, nothing pushed)
- R3 reported 801 "openai_anthropic_key" hits, all in results/phase8/data_checksums.sha256: the pattern sk-... matched
  inside BIDS file names ("task-HoldR_acq-..."). No secret was present.
- Fix: token patterns must start a word (not preceded by a letter, digit, "_" or "-"); private-key and password rules
  unchanged; hit summary by type and file added. Pass rule unchanged (0 hits). Tested: "task-HoldR_..." not flagged,
  real-style sk-ant-/ghp_ tokens flagged.

## 2026-12-20 — Step 9.2 run 2: check PASS, push refused (account password used instead of a token)
- Added from the author's earlier release procedure: R5 working tree clean (must pass); R6 report of personal directory
  paths in tracked text files (report only: locked files are not edited, history is not rewritten). Authentication:
  fine-grained personal access token, typed at the prompt only, never stored in the repository.

## 2026-12-20 — Step 9.2 PASS; step 9.3 definitions (tables)
- 9.2: main 2041f71 and 9/9 lock tags on https://github.com/raviraja1218/dbs_posterior_rl; pre-push check R1-R5 PASS;
  R6 report: /home/raviraja in 16 locked log files (kept; history not rewritten). Auth restored to the author's saved
  credential helper (store) after a cache helper set in this phase had replaced it.
- 9.3: scripts/p9_3_tables.py builds Table 1-3, S1, S2, S3a-c, S4a-b (CSV + LaTeX) from locked files; every cell traced
  (paper/tables/table_trace.csv: source file + row/column or key path + format rule); check re-reads each source,
  re-formats and compares with the written table. Target: 0 mismatches. Formats: shrinkage/coverage 3 dp, returns 2 dp,
  beta reduction as % with 1 dp, p < 0.001 as 2 significant digits.

## 2026-12-20 — Step 9.3 PASS (1,167 cells, 0 mismatches); step 9.4 definitions
- Figures: PDF/PNG dates fixed via SOURCE_DATE_EPOCH (2027-01-01) so rebuilds are byte-identical; content unchanged.
- scripts/p9_reproduce.py: rebuilds paper/figures and paper/tables from locked results, compares with the committed files
  (CSV/LaTeX/PDF bytes; TIFF/PNG pixels), restores the committed files; target 0 differences.
- scripts/p9_4_fresh_clone.sh: clone from GitHub into a temporary folder, link data/, run p9_reproduce.py; PASS = 0
  differences -> results/phase9/logs/fresh_clone_check.txt.
- scripts/p9_4_package.sh: environment.yml + requirements.txt (exported from dbsrl), full README, paper/data_availability.txt,
  results/phase9/tables/zenodo_manifest.csv (data/p1_validation_runs, p2_cohort, p3_features, p5_sanity_r2, p8_features;
  OpenNeuro recordings not included). Zenodo record published only at submission.

## 2026-12-20 — Step 9.4 run 1: fresh-clone FAIL (locked file overwritten), corrected
- p9_4_package.sh wrote requirements.txt (locked) and possibly README.md; the fresh clone's verify_locked caught it
  ("checksum mismatch in locked file: requirements.txt"). The failed check is kept in history (commit 1de3346).
- Fix: every locked file changed since phase8-locked restored from that tag; the new root environment.yml removed.
  Final environment exported to results/phase9/environment_final.yml and requirements_final.txt; the full README goes to
  .github/README.md when README.md is locked. Package script now never writes a file listed in any phase lock.
