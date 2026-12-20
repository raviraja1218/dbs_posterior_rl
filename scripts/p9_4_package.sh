#!/usr/bin/env bash
# Step 9.4 reproducibility package: environment.yml, requirements.txt, full README.md, paper/data_availability.txt and
# the Zenodo manifest (results/phase9/tables/zenodo_manifest.csv: files, sizes, SHA-256; the archive itself is
# published only at submission).
set -euo pipefail
cd "$(dirname "$0")/.."
# Files listed in any phase lock are never rewritten (CHANGE_LOG 9.4 run 1): exports go to results/phase9/, and the full
# README goes to .github/README.md (GitHub shows it in place of the root README) if the root README.md is locked.
locked() { cat results/phase*/checksums.sha256 | awk '{print $2}' | sed 's/^\*//' | grep -qxF "$1"; }
mkdir -p results/phase9
ENV=results/phase9/environment_final.yml; REQ=results/phase9/requirements_final.txt
conda env export -n dbsrl --no-builds | grep -v "^prefix:" > $ENV
pip freeze --exclude-editable | grep -v " @ file://" > $REQ
echo "$ENV: $(grep -c '' $ENV) lines; $REQ: $(grep -c '' $REQ) packages"
README=README.md; if locked README.md; then README=.github/README.md; mkdir -p .github; fi
echo "full README written to $README"

cat > "$README" <<'RD'
# dbs_posterior_rl

**Posterior-conditioned closed-loop deep brain stimulation for Parkinson's disease: an in-silico study.**

A spiking basal-ganglia network (JAX, GPU) generates 200 virtual patients with different hidden network settings.
Simulation-based inference (an ensemble of neural posterior estimators) estimates each patient's settings, with their
uncertainty, from a 60 s device recording. Reinforcement-learning controllers (TD3) use these posteriors to set the
stimulation amplitude every 100 ms. They are compared with continuous DBS, threshold-based adaptive DBS (single, dual)
and PI control on 150 held-out test patients, under pre-registered hypotheses (H1-H4), and the estimator is applied to
real resting STN-LFP recordings (OpenNeuro ds004998).

This is a computational study. It makes no clinical claim. Every pre-registered hypothesis is reported, including those
that did not hold; deviations are recorded in `CHANGE_LOG.md`.

## Status

Manuscript in preparation. Phases 0-8 are complete and locked: tags `phase0-locked` ... `phase8-locked`, each phase's
result files checksummed in `results/phaseN/checksums.sha256` (data files in `results/phaseN/data_checksums.sha256`),
and a frozen `results/phaseN/GATE_REPORT.md`.

## Reproduce the paper's figures and tables (one command)

```bash
conda env create -f results/phase9/environment_final.yml   # environment "dbsrl" (Python 3.10)
# or: pip install -r results/phase9/requirements_final.txt
conda activate dbsrl
ln -s /path/to/simulation_data data        # see "Data" below
python scripts/p9_reproduce.py             # rebuilds paper/figures and paper/tables, compares with the committed files
```

`p9_reproduce.py` rebuilds all 14 figures (`paper/figures`, TIFF 600 dpi + PDF) and all tables (`paper/tables`, CSV +
LaTeX) from the locked results only, and reports any difference (tables and PDFs byte for byte, images pixel for pixel).
Every table cell is traced to its source file in `paper/tables/table_trace.csv`; every figure's sources and their
SHA-256 are in `results/phase9/logs/figures_log.txt`.

## Phases

| Phase | What | Scripts | Results |
|---|---|---|---|
| 0 | Environment, provenance tooling, pre-registration | `scripts/p0_*` | `results/phase0` |
| 1 | Spiking network (JAX) validated against the reference model and Brian2; mean-field model | `scripts/p1_*` | `results/phase1` |
| 2 | Prior over 10 hidden settings; 200 virtual patients (50 development, 150 sealed test); simulation bank | `scripts/p2_*` | `results/phase2` |
| 3 | Feature pipeline; neural posterior estimators (ensemble of 5) | `scripts/p3_*` | `results/phase3` |
| 4 | Patient posteriors, identifiability (H1), predictive checks | `scripts/p4_*` | `results/phase4` |
| 5 | Closed-loop environment, reward, baseline controllers | `scripts/p5_*` | `results/phase5` |
| 6 | RL controllers: nominal, prior-randomised, posterior-randomised, posterior-conditioned | `scripts/p6_*` | `results/phase6` |
| 7 | Test-set evaluation (H2), Sobol sensitivity (H3), model-mismatch robustness (H4), ablations, statistics | `scripts/p7_*` | `results/phase7` |
| 8 | Real-data check on OpenNeuro ds004998 (resting STN-LFP, MedOff/MedOn) | `scripts/p8_*` | `results/phase8` |
| 9 | Figures, tables, reproducibility, manuscript | `scripts/p9_*`, `src/dbsrl/plotting` | `paper/`, `results/phase9` |

Code: `src/dbsrl` (simulator, cohort, features, inference, RL, plotting). Configurations: `configs/`.

## Data

`data/` is not in this repository (it is listed in `.gitignore`); it is a link to a local folder holding the simulation
outputs (virtual cohort recordings, simulation bank, intermediate runs). The files needed to rebuild every figure and
table are listed with their SHA-256 in `results/phase9/tables/zenodo_manifest.csv` and will be archived on Zenodo with a
DOI at submission. The real recordings come from OpenNeuro ds004998 and are not redistributed; obtain them from
OpenNeuro and run `scripts/p8_1_download.py`.

## Licence

Code: MIT (`LICENSE`). Results, figures and tables: CC BY 4.0.
RD

cat > paper/data_availability.txt <<'DA'
Data Availability (draft for the manuscript; the DOI is added at submission)

All code, configuration files, locked result tables, trained estimators and policies, and the scripts that build every
figure and table are available at https://github.com/raviraja1218/dbs_posterior_rl (release archived on Zenodo, DOI:
[added at submission]). The feature-level virtual-cohort data and the virtual cohort recordings needed to rebuild the
figures are archived in the same Zenodo record (file list and SHA-256: results/phase9/tables/zenodo_manifest.csv).
The real recordings analysed in Phase 8 are the publicly available OpenNeuro dataset ds004998 and are not redistributed.
DA

python - <<'PY'
import csv, hashlib, pathlib
R = pathlib.Path(".")
dirs = ["data/p1_validation_runs", "data/p2_cohort", "data/p3_features", "data/p5_sanity_r2", "data/p8_features"]
rows = []
for d in dirs:
    for f in sorted((R / d).resolve().rglob("*")):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            rel = d + "/" + str(f.relative_to((R / d).resolve()))
            rows.append({"file": rel, "bytes": f.stat().st_size, "sha256": h.hexdigest()})
out = R / "results/phase9/tables"; out.mkdir(parents=True, exist_ok=True)
with open(out / "zenodo_manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256"]); w.writeheader(); w.writerows(rows)
print(f"zenodo manifest: {len(rows)} files, {sum(r['bytes'] for r in rows) / 2**30:.2f} GB (from {', '.join(dirs)})")
PY
echo "package written: $ENV, $REQ, $README, paper/data_availability.txt, results/phase9/tables/zenodo_manifest.csv"
