---
title: Roadmap
type: plan
tags: [plan, phases]
updated: 2026-12-17
---

# Roadmap (≈ 5 weeks, winter break 2026–27)

Goal: a finished independent project: a reproducible repo with a README that summarises it in 3 minutes. No fixed deadline; the week labels are a pacing guide only.
Update checkboxes as work is done. One phase at a time.

## Phase 0 — Setup (½ day)
- [x] Create `.venv`, install `requirements.txt` (+ `requirements-lock.txt`, see [[decisions/0003-dependency-lockfile]])
- [x] `git init`, first commit, push to GitHub (DungLe-304) — remote `origin` set up; Tony pushes manually (local `main` 13 commits ahead at the 2026-12-15 session 3 wrap)
- [x] Download data with `scripts/download_data.sh` (S3 mirror, see [[decisions/0002-data-download-s3-mirror]])
- [x] Verify file counts: 20,336 (A) and 20,000 (B) — verified 2026-12-15, 0 MD5 mismatches

## Phase 1 — Loading & EDA / dataset shift (Week 1)
- [x] `src/config.py` (paths, SEED, variable groups from the real header)
- [x] `src/load.py`: all `.psv` → `data/processed/hourly.parquet` with patient_id, hospital, hour, septic_patient, onset_iculos, positive_at_entry
- [x] `notebooks/01_eda.ipynb`:
  - [x] Patients, rows, length-of-stay distribution per hospital
  - [x] Sepsis prevalence (patient-level and row-level) per hospital; onset-hour distribution
  - [x] Missingness rate per variable × hospital (dumbbell plot, `eda_missingness.png`)
  - [x] Distributions of key vitals/labs A vs B; standardized mean differences
  - [x] Patients positive at/near admission
- [x] Record 5–10 bullet findings in the devlog; log design choices in `decisions/`
- **Done when:** a clear figure shows that A and B differ, and the parquet loads in < 10 s.

## Phase 2 — Features & splits (Week 2)
- [x] `src/features.py`: forward-fill, hours-since-last-measurement and 24 h measurement counts (these encode missingness; no separate binary indicators), rolling 6/12 h stats, shock index, SIRS count, partial qSOFA — 191 features; ICULOS excluded by default — [[decisions/0006-exclude-iculos-time-features]], [[decisions/0009-icu-unit-encoding]]
- [x] `src/clean.py`: fixed cleaning rules — [[decisions/0007-cleaning-rules]], [[decisions/0008-calcium-unit-mix]]
- [x] `src/splits.py`: per-hospital 80/20 patient split (stratified by septic_patient) + StratifiedGroupKFold (5) on the 80% — [[decisions/0010-patient-splits]]
- [x] `tests/test_no_leakage.py`: features at hour t unchanged when future rows are deleted/perturbed (20 synthetic patients at every hour; 30 real patients)
- [x] `tests/test_splits.py`: no patient in both train and test
- [x] Shortcut diagnostic: `results/tables/label_rate_by_iculos.csv` (notebook section 7)
- **Done when:** tests pass; feature matrix for both hospitals saved as parquet. ✅ 2026-12-15 (`features.parquet`, `splits.parquet`)

## Phase 3 — Models & internal/external evaluation (Week 3)
- [x] `src/evaluate.py`: AUROC, AUPRC, utility (validated against official code), calibration, alert burden, bootstrap CIs
- [x] `tests/test_utility.py`
- [x] Clinical baselines (SIRS, partial qSOFA), logistic regression, LightGBM — [[decisions/0014-phase3-models]]
- [x] Threshold chosen on training-hospital OOF predictions, frozen — [[decisions/0015-tuning-threshold-freeze-protocol]]
- [x] Sensitivity cohorts S1/S2 and both RQ1 contrasts; H1 verdict — [[decisions/0016-early-septic-sensitivity-cohorts]], [[decisions/0017-evaluation-metrics-and-bootstrap]]
- [x] Full validation matrix for all models → `results/tables/`
- **Done when:** the 2×2 matrix table with CIs exists for every model.

## Phase 4 — Explanation & mitigation (Week 4)
Plan: [[superpowers/plans/2026-12-16-phase4-mitigation]]. Decisions 0018–0023. All Phase 4 analyses are post-Phase 3. Results: [[results-phase4]].
- [x] SHAP (out-of-fold on own hospital) for models trained on A and on B: A→B missed vs detected, B→A over-alerts, top-15 rankings — [[decisions/0023-shap-explanation-design]]
- [x] Fix / ablation: no missingness signal (measurement group + unit flags dropped, donor imputation) — [[decisions/0022-missingness-and-ablation-arms]]
- [x] Ablation: no unit flags — [[decisions/0022-missingness-and-ablation-arms]]
- [x] Ablation: default features + ICULOS — [[decisions/0006-exclude-iculos-time-features]]
- [x] Sensitivity: A→B with uncorrected Calcium (unit mix) — [[decisions/0008-calcium-unit-mix]]
- [ ] ~~Sensitivity: excluding positive-at-entry patients~~ moved to Phase 3 (evaluation-only, S1/S2) — [[decisions/0016-early-septic-sensitivity-cohorts]]
- [x] Fix: vital signs only — [[decisions/0018-phase4-fix-arms]]
- [x] Fixes with target labels (new threshold; intercept / intercept + slope recalibration) at budgets 250 / 1,000 / 4,000 / all — [[decisions/0019-target-label-budgets]]
- [x] Pooled A+B training (plus pooled_n / local_n budget curves)
- [x] H2 verdict (80%): not supported in either direction. H3 verdict (test20): A→B not supported ((i) False, (ii) True), B→A supported ((i) True, (ii) True) — [[decisions/0021-phase4-primary-measures-h2-h3]]
- [x] Test20 scored once, after dev run, code review and freeze (2026-12-17) — [[decisions/0020-phase4-evaluation-protocol]]
- [ ] *(Optional)* GRU/LSTM with PyTorch on the M4 GPU (`mps`)
- [x] RQ3 results table, label-budget figure and H2/H3 summaries — [[results-phase4]]
- **Done when:** a results table answers RQ2 and RQ3. ✅ 2026-12-17 (the optional GRU/LSTM was not done)

## Phase 5 — README summary & polish (Week 5)
Scope reduced on 2026-12-17: [[decisions/0024-phase5-scope]]. Plan: [[superpowers/plans/2026-12-17-phase5-summary]]. Committed results only; no new experiments and no test20 rerun.
- [x] Scope update: brief, roadmap, AGENTS
- [x] `src/summary.py`: main figure and summary table from the committed CSVs; `src.phase4_report` works on a fresh clone
- [x] README as a project summary; MIT `LICENSE` for the code
- [x] Tony wrote the short answer and the plain-words lines (2026-12-17); he decided against a separate section on AI-agent use; the README has one line under Approach instead: "Built with Claude Code as a coding assistant."
- [x] Light fresh-clone check: install, tests that need no patient data, rebuild the summary from the committed CSVs
- [x] Pre-publication check of the full git history: patient-level data, secrets, credentials, local paths
- [x] Project page in `site/` and the 1-page PDF printed from it (`reports/summary.pdf`); numbers checked by `tests/test_site.py`
- [x] GitHub Actions workflow that publishes only `site/` and the PDF (`.github/workflows/pages.yml`)
- [ ] Tony: push, and set Pages → Source to "GitHub Actions"
- **Done when:** the README is approved by Tony and the fresh-clone and pre-publication checks pass.

## Related notes
[[project-brief]] · [[handoff]] · [[data]] · [[evaluation]]
