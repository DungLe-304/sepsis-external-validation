---
title: 0014 — Phase 3 models: LightGBM, logistic regression, rule baselines, no class weights
type: decision
id: 0014
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, models]
---

# 0014 — Phase 3 models: LightGBM, logistic regression, rule baselines, no class weights

## Context
[[project-brief]] §6.3 lists a clinical rule baseline, logistic regression and gradient boosting (XGBoost *or* LightGBM). Each hospital's 80% is about 620k rows × 190 features, tuned with 5-fold CV on a 16 GB M4 MacBook Air. [[decisions/0012-missingness-encoding]] proposed adding missingness indicators inside the LR pipeline. [[data]] pitfall 4 suggested class weights for the ~2% positive rows.

## Options considered
**Main model**
1. **XGBoost** (`hist`): deterministic on CPU by default; usually slower and heavier here.
2. **LightGBM (chosen):** faster and lighter on CPU, NaN-native, exact TreeExplainer SHAP for Phase 4. Not bit-reproducible across thread counts unless run deterministically.
3. Both: doubles tuning time and comparisons for little gain.

**LR missingness**
1. No indicators: LR loses the signal LightGBM gets from NaNs; unfair comparison.
2. One custom indicator per variable (34): less redundant, custom code, loses "no value in window" flags.
3. **`SimpleImputer(add_indicator=True)` (chosen):** standard, fitted on training folds only; about 180 indicators, many duplicates, handled by L2.

**Class weights**
1. Class weights / `scale_pos_weight`: shift every predicted probability upward; models are miscalibrated even internally.
2. Weights + internal calibrator: more moving parts; overlaps with the Phase 4 recalibration experiment.
3. **No weights (chosen).**

## Decision
Approved by Tony, 2026-12-15:
- **LightGBM** is the main model: objective `binary`, metric `binary_logloss`, learning rate 0.05, bagging 0.8 every iteration, `deterministic=True`, `force_row_wise=True`, `seed=2027`, a fixed `num_threads = 4` (chosen in the Phase 3 Task 8 timing, see below; never changed after the freeze). Search grid: `num_leaves` {15, 31, 63, 127}, `min_child_samples` {50, 200, 1000}, `feature_fraction` {0.5, 0.8, 1.0}, `lambda_l2` {0, 1, 10}; 12 configurations drawn with `ParameterSampler(random_state=2027)`. No XGBoost in Phase 3.
- **Logistic regression:** `SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=False)` → `StandardScaler` → L2 `LogisticRegression` (lbfgs, `max_iter=2000`). **C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}**, chosen by CV log-loss. A best C at either edge of the grid is flagged (`at_grid_edge`) and reported. A `ConvergenceWarning` is raised as an error; any fix (e.g. a larger `max_iter`) is recorded here as an amendment, never suppressed. Same 190 features as LightGBM. This confirms [[decisions/0012-missingness-encoding]].
- **Rule baselines:** `score__sirs` (0–4) and `score__qsofa_partial` (0–2) used directly as risk scores; threshold chosen by utility on the training hospital's whole 80% (nothing is fitted). Calibration metrics are not applicable to them.
- **No class weights** for any model: unweighted log-loss.

## Reasoning
- LightGBM fits the hardware budget (5 folds × 12 configs × 2 hospitals); the deterministic settings satisfy [[AGENTS]] constraint 7.
- LR indicators give LR the same missingness information as LightGBM, so the model comparison is fair. Collinear duplicate indicators are harmless under L2; LR coefficients are not interpreted (Phase 4 explanation uses SHAP on LightGBM).
- An indicator is only added for columns with missing values in the training data; a column never missing at A but missing at B is imputed without a flag. That is correct under constraint 4 and is noted in the report.
- Calibration is a headline outcome (H1), and Phase 4 recalibration needs a starting point that is calibrated internally. Class weights would mix weighting damage into the external calibration loss. Imbalance is instead handled by the utility-optimal threshold and by imbalance-aware metrics (AUPRC, utility).
- The C grid spans four orders of magnitude so a best value inside the grid is meaningful; an edge value signals the grid should be extended.

## Consequences
- `src/models.py`: `make_logreg`, `fit_logreg`, `make_lgbm`, `lgbm_configs`, `RULES`, `MODEL_NAMES`, `predict_scores` (float32); constants in `src/config.py`.
- **Thread count fixed (Task 8, 2026-12-15): `num_threads = 4`.** The middle grid configuration with 300 trees on the dev subsample took 2.9 s and 3.5 s at 4 threads vs 3.5 s and 3.8 s at 8. One full-size CV fold fit with early stopping took 6.9 s at 4 vs 6.8 s at 8, a tie with the same best iteration. Since 8 is no faster, 4 was chosen, which also leaves the M4 Air's other cores free. LR at C = 1 (the least regularised grid value) converged on both the dev data (1.6 s) and a full-size fold (11.6 s); C = 1e-4 also converged (8.4 s).
- **Implementation notes (Task 5, 2026-12-15):** scikit-learn 1.10 deprecates `C` in `LogisticRegression`; the code passes `alpha = 1/C` (scikit-learn documents this as an identical fit) and `l1_ratio = 0` (L2). The grid is still reported as C. LightGBM is configured with scikit-learn parameter names (`colsample_bytree` = feature_fraction, `reg_lambda` = lambda_l2, `subsample` = bagging_fraction, `n_jobs` = num_threads, `random_state` = seed) to avoid alias conflicts; a test checks that the values reach the booster.
- [[data]] pitfall 4 now says "no class weights".
- Tuning protocol: [[decisions/0015-tuning-threshold-freeze-protocol]].

## Links
[[project-brief]] · [[data]] · [[decisions/0012-missingness-encoding]] · [[decisions/0015-tuning-threshold-freeze-protocol]] · [[superpowers/plans/2026-12-15-phase3-models-evaluation]]
