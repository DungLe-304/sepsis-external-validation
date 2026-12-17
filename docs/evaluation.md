---
title: Evaluation Protocol
type: reference
tags: [evaluation, metrics]
updated: 2026-12-17
---

# Evaluation Protocol

All metrics are computed for every cell of the validation matrix (A→A, A→B, B→B, B→A) and every model. Exact definitions: [[decisions/0017-evaluation-metrics-and-bootstrap]].

## 0. Test sets and contrasts
- **Primary test set:** each hospital's held-out 20% (`test20`); the external cells use the *other* hospital's `test20`. **Secondary:** the whole other hospital, for external cells only — [[decisions/0013-external-test-set-and-rq1-contrasts]].
- **RQ1 contrasts:** primary = imported vs local on the same patients (paired bootstrap); secondary = same-model drop (unpaired). **AUROC is the primary metric**; the rest are secondary.
- **Cohorts:** all patients (headline); S1 without positive-at-entry septic patients; S2 without septic patients whose first positive row index is < 6 — [[decisions/0016-early-septic-sensitivity-cohorts]]. Prevalence changes across cohorts, so it is reported with every cohort.
- **Protocol:** everything is tuned and frozen on the training hospital's 80%; the test sets are scored once — [[decisions/0015-tuning-threshold-freeze-protocol]].

## 1. Discrimination (row/hour level)
- **AUROC** — threshold-free ranking quality.
- **AUPRC** — more informative under ~2% prevalence; always report the prevalence baseline next to it.

## 2. PhysioNet 2019 normalized utility score (patient-hour level)
Rewards timely alarms, penalises late/missed ones heavily and false alarms lightly.
- **Septic patients:** a positive prediction earns a reward that rises from 0 at 12 h before onset to **+1.0** at 6 h before onset, then falls to 0 at 3 h after onset; a positive prediction more than 12 h early costs **−0.05**. A missed hour costs nothing up to 6 h before onset, then a penalty that grows to **−2.0** at 3 h after onset.
- **Non-septic patients:** each positive prediction costs up to **−0.05**; negative predictions score 0.
- Sum over all patients and hours, then normalise: **optimal classifier = 1, never-predict-positive = 0**.
- Implement in `src/evaluate.py`, and **verify against the official code** (github.com/physionetchallenges/evaluation-2019) on a few patients in `tests/test_utility.py`.
- Utility requires a binary threshold: choose it on the *training hospital's* out-of-fold CV predictions (float32 scores, maximising utility, with "never alert" as a candidate), then freeze it for internal and external tests.
- The official code is vendored in `tests/reference/` (commit `467c49b`, BSD-2-Clause) and `tests/test_utility.py` checks our implementation against it.

## 3. Calibration
- Calibration plot (reliability curve, 10 quantile bins) for internal vs external.
- **Calibration-in-the-large** (intercept) and **calibration slope** (logistic recalibration of logit(p)).
- **Brier score**.
- Expected: calibration breaks more than AUROC under hospital shift (H1).

## 4. Clinical / operational metrics at a fixed threshold
- **Patient-level sensitivity:** fraction of septic patients with ≥1 alert in [onset − 12 h, onset + 3 h].
- **Median lead time:** onset − ICULOS of the first alert in that window, over detected septic patients.
- **Alert burden:** alert episodes (0→1 transitions) per 100 patient-days; % of non-septic patients with ≥1 alert; alert precision P(SepsisLabel = 1 | alert).
- Report how these change when a threshold chosen at hospital A is used unchanged at hospital B.

## 5. Uncertainty
- 95% CIs by **patient-level bootstrap** (resample patients with replacement, B = 1,000; B = 50 in the development run).
- Differences on the same test patients (imported vs local; model vs model) use a **paired** bootstrap (same patient draws); differences across test sets (same-model drop) use independent draws.

## 5b. Pre-specified H1 rule
Per direction (A→B, B→A), LightGBM primary and LR secondary: H1 is supported if (a) the imported model's calibration intercept CI excludes 0 or its slope CI excludes 1, (b) on such a measure the imported model is further from ideal than the local model on the same patients, and (c) the imported-vs-local AUROC loss is < 0.05. Full text: [[decisions/0017-evaluation-metrics-and-bootstrap]].

## 5c. Phase 4 (post-Phase 3) protocol and measures
- Designed after the Phase 3 test results; every Phase 4 table has `stage` (`explore80` / `test20`) and `post_phase3 = True`. Outputs live in `results/phase4/`; Phase 3 artifacts are protected by a checksum manifest — [[decisions/0020-phase4-evaluation-protocol]].
- Exploration uses the 80% splits only (fold-anchored, nested label-budget draws; spread across draws is never called a CI) — [[decisions/0019-target-label-budgets]].
- **Gain** (`gain`, `gain_*`, `diff` columns of the Phase 4 tables) = arm − Phase 3 imported model on the same patients. **Sign convention:** for AUROC and utility a positive gain is better; for **Brier and log-loss a negative gain is better** (lower loss). Confirmed by Tony, 2026-12-17 — [[decisions/0021-phase4-primary-measures-h2-h3]].
- Primary measure per fix: AUROC (pooled, no_missing, vitals_only), utility (threshold), Brier with log-loss alongside (recalibration). Test20 headline: pooled vs imported (AUROC) and threshold at n = 1,000 vs imported (utility), per direction. H2 and H3 rules: [[decisions/0021-phase4-primary-measures-h2-h3]].
- **Status (2026-12-17): `test20` was scored once and is spent for Phase 4.** All 36 planned comparisons are in `p4_test20_comparisons.csv`. `src.phase4_eval` refuses a rerun without `--force --reason`. Results: [[results-phase4]].
- **Two kinds of interval, never mixed:**
  - test20 rows and the 80% arm comparisons: 95% patient-bootstrap CI (B = 1,000 and B = 200), not adjusted for multiplicity;
  - 80% label budgets: spread across draws, which is not a CI.
- **How to describe the arms:**
  - `pooled` uses **all** target labels, so it is not a low-label fix. It is reported against the imported model and against the local model.
  - `pooled_n` and `local_n` are exploratory and exist on the 80% only.
  - `iculos` and `no_unit` are ablations, not fixes ([[decisions/0006-exclude-iculos-time-features]]).
  - A threshold result is always shown with its change in patient sensitivity and false alarms.
  - "H2 not supported" does not mean that missingness is irrelevant: the `no_missing` arm leaves it detectable.

## 6. Baselines to beat / compare
- Clinical rule baseline (SIRS-like / qSOFA-like from available variables).
- Logistic regression.
- Main model: LightGBM — [[decisions/0014-phase3-models]].

## 7. Output format
- `results/tables/metrics_<model>.csv`: model, train_hosp, test_hosp, test_set (test20/whole), cohort (all/S1/S2), setting (internal/external), metric, value, ci_low, ci_high, n_valid, n_patients, n_septic, prevalence.
- `results/tables/differences.csv`: model, contrast (imported_vs_local / same_model_drop / model_vs_model), direction, cohort, comparison (which minus which, e.g. `local B - imported A`), metric, diff, ci_low, ci_high, n_valid, paired, primary_metric.
- `results/tables/reliability_{logreg,lgbm}.csv`: 10-quantile-bin reliability tables per cell; `results/tables/oof_reliability_<model>_<hosp>.csv`: the same on training-hospital OOF scores.
- `results/frozen/final_eval_run.json`: one entry per final-evaluation run (timestamp, git commit, n_boot, reason, status `started` → `completed`).
- Conventions: calibration metrics of the rule baselines are not applicable (value NaN, `n_valid = 0`). A rule's score does not depend on the training hospital, so its imported-vs-local AUROC difference is 0 by construction; only threshold-dependent metrics differ.
- `results/tables/h1_verdict.csv`: model, primary_model, direction, cohort, criterion_a, a_measure, criterion_b, criterion_c, auroc_loss, supported.
- Row-level predictions are saved under `data/processed/predictions/` (gitignored) so every table can be recomputed without retraining.
- Figures at 300 dpi in `results/figures/`, English labels, consistent hospital colours.

- **Phase 4:** `results/phase4/tables/` and `results/phase4/figures/`; file list in [[data]] (Phase 4 artifacts contract). `rq3_results.csv` columns: tier, stage, comparison_id, model, arm, role (fix / ablation / reference), target_labels, budget, direction, metric, reference, estimate, value, low, high, interval (which says whether it is a CI or a spread), n_repeats, post_phase3.

## 8. Key figures planned
1. Validation-matrix heatmap (AUROC / AUPRC / utility).
2. Calibration curves: internal vs external, before vs after recalibration.
3. SHAP ranking: union of each model's top 15 features, model trained on A vs on B — done, `results/phase4/figures/shap_top_features.png`.
4. Dataset shift: missingness rates and standardized mean differences A vs B.
5. Alert burden vs patient-level sensitivity curves for A and B.
6. Label-budget curves (80% splits, spread across draws) — done, `results/phase4/figures/p4_budget_curves.png`.

## Related notes
[[project-brief]] · [[data]] · [[results-phase4]] · [[roadmap]]
