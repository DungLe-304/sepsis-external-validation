---
title: Evaluation Protocol
type: reference
tags: [evaluation, metrics]
updated: 2026-12-15
---

# Evaluation Protocol

All metrics are computed for every cell of the validation matrix (A→A, A→B, B→B, B→A) and every model.

## 1. Discrimination (row/hour level)
- **AUROC** — threshold-free ranking quality.
- **AUPRC** — more informative under ~2% prevalence; always report the prevalence baseline next to it.

## 2. PhysioNet 2019 normalized utility score (patient-hour level)
Rewards timely alarms, penalises late/missed ones heavily and false alarms lightly.
- **Septic patients:** a positive prediction between 12 h before and 3 h after onset earns up to **+1.0**; predicting more than 12 h early costs up to **−0.05**; late or missed detection costs up to **−2.0**.
- **Non-septic patients:** each positive prediction costs up to **−0.05**; negative predictions score 0.
- Sum over all patients and hours, then normalise: **optimal classifier = 1, never-predict-positive = 0**.
- Implement in `src/evaluate.py`, and **verify against the official code** (github.com/physionetchallenges/evaluation-2019) on a few patients in `tests/test_utility.py`.
- Utility requires a binary threshold: choose it on the *training hospital's* validation folds (maximising utility), then freeze it for internal and external tests.

## 3. Calibration
- Calibration plot (reliability curve, 10 quantile bins) for internal vs external.
- **Calibration-in-the-large** (intercept) and **calibration slope** (logistic recalibration of logit(p)).
- **Brier score**.
- Expected: calibration breaks more than AUROC under hospital shift (H1).

## 4. Clinical / operational metrics at a fixed threshold
- **Patient-level sensitivity:** fraction of septic patients with ≥1 alert in [onset − 12 h, onset + 3 h].
- **Median lead time** of the first true alert before onset.
- **Alert burden:** alerts per 100 patient-days; positive predictive value of alerts.
- Report how these change when a threshold chosen at hospital A is used unchanged at hospital B.

## 5. Uncertainty
- 95% CIs by **patient-level bootstrap** (resample patients with replacement, B = 1,000; reduce to 200 during development).
- For internal vs external differences, bootstrap the difference.

## 6. Baselines to beat / compare
- Clinical rule baseline (SIRS-like / qSOFA-like from available variables).
- Logistic regression.
- Main model: XGBoost/LightGBM.

## 7. Output format
- `results/tables/metrics_<model>.csv` with columns: model, train_hosp, test_hosp, setting (internal/external), metric, value, ci_low, ci_high.
- Figures at 300 dpi in `results/figures/`, English labels, consistent hospital colours.

## 8. Key figures planned
1. Validation-matrix heatmap (AUROC / AUPRC / utility).
2. Calibration curves: internal vs external, before vs after recalibration.
3. SHAP top-15 features: model trained on A vs on B.
4. Dataset shift: missingness rates and standardized mean differences A vs B.
5. Alert burden vs patient-level sensitivity curves for A and B.

## Related notes
[[project-brief]] · [[data]] · [[roadmap]]
