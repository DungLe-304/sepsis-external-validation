---
title: Phase 3 plan — models and internal/external evaluation
type: plan
date: 2026-12-15
status: approved 2026-12-15 (revision 3: Tony's 10 review points + 5 approval amendments)
agent: claude-code
tags: [plan, phase3, models, evaluation]
---

# Phase 3 — Models and Internal/External Evaluation: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

On approval, this file is copied to `docs/superpowers/plans/2026-12-15-phase3-models-evaluation.md` as part of Task 1.

## Context

Phase 2 produced `features.parquet` (1,552,210 rows; 191 features, of which 190 are used by default because ICULOS is excluded) and `splits.parquet` (80/20 split per hospital, plus 5 stratified group folds on the 80%). Phase 3 answers **RQ1**: how much do discrimination, utility and calibration drop when a sepsis model moves between hospitals A and B? It produces the 2×2 validation matrix with patient-bootstrap CIs for a clinical-rule baseline, logistic regression and LightGBM. Everything is tuned and frozen on the training hospital's 80% before any test patient is scored. The test sets are then scored once.

**Goal:** frozen models and thresholds per training hospital, row-level test predictions, and a metrics table with 95% patient-bootstrap CIs for every model × cell. Also: the pre-specified RQ1 contrasts and the H1 verdict, plus two pre-registered sensitivity cohorts for patients who are septic early in their record.

**Architecture:**
- `src/utility.py`: the challenge score, vectorised and validated against the vendored official code.
- `src/evaluate.py`: the other metrics.
- `src/bootstrap.py`: patient-level resampling through per-patient weights.
- `src/models.py`: model factories.
- `src/train.py`: cross-validation, tuning, threshold selection and freezing, using training patients only.
- `src/final_eval.py`: the single test-set run, the contrasts and the H1 verdict.

**Tech stack:** Python ≥ 3.12, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, lightgbm 4.7.0, statsmodels (used only as a reference in tests), pytest.

**Spec:** [[project-brief]] §4–6, [[evaluation]], [[roadmap]] Phase 3, [[AGENTS]] hard constraints, decisions 0004, 0005, 0010 and 0012, the five answers settled with Tony, and Tony's 10 review points (2026-12-15).

## Decisions settled with Tony (2026-12-15)

| # | Question | Decision | Reason |
|---|---|---|---|
| Q1 | External test set | **Primary:** the other hospital's held-out 20%. **Secondary:** the whole other hospital, **for the external cells (A→B, B→A) only**, in a supplementary table from the same final run. Internal cells use the 20% only, because "whole" would include the model's own training patients. | Same patients as the internal test, so differences can be paired. Phase 4 recalibration and pooled training draw target data from the 80%, so the 20% stays the same test set across Phases 3–4. |
| Q1b | RQ1 contrasts | Both contrasts, each with a CI. **Primary:** imported vs local on the same patients (A→B vs B→B on B-test; B→A vs A→A on A-test), paired bootstrap. **Secondary:** same-model drop (A→A vs A→B), unpaired bootstrap with independent resampling per test set. **AUROC is the primary metric for both contrasts; all other metrics are secondary.** | The primary contrast isolates where the model was trained. The same-model drop mixes the model's transfer with how hard each test set is (for example, prevalence 8.8% vs 5.7% moves AUPRC). |
| Q2 | Main model | **LightGBM** with `deterministic=True`, `force_row_wise=True`, `seed=2027` and a fixed thread count (4 or 8, whichever is faster in Task 8). No XGBoost in Phase 3. | Fast and memory-light on the M4 Air, uses NaNs natively, has exact TreeExplainer support. The settings make it reproducible (constraint 7). |
| Q3 | LR missingness | `SimpleImputer(strategy="median", add_indicator=True)` → `StandardScaler` → L2 `LogisticRegression`. **C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}**, chosen by CV log-loss. A best C at either edge of the grid is flagged. A `ConvergenceWarning` is raised as an error and must be resolved, not ignored. Fitted on training folds only. Same 190 features as LightGBM. | Gives LR the missingness signal LightGBM gets from NaNs, so the comparison is fair. Duplicate indicators are collinear, which L2 handles; LR coefficients are not interpreted. |
| Q4 | Early-septic sensitivity | Headline uses all patients. **S1:** exclude `positive_at_entry` (A 36/358 test septic, B 44/228). **S2:** exclude septic patients whose first positive row index is < 6, so row index 5 is excluded and 6 is kept (A 81/358, B 67/228). Evaluation only (same frozen models and thresholds). Metrics **and both RQ1 contrasts** are computed with CIs for S1 and S2 in the Phase 3 final run. Prevalence falls in S1/S2, so AUPRC and the alert metrics are not comparable across cohorts without it; `n_septic` and `prevalence` are reported for every cohort. | Under 6 rows of data before the label turns on means part of the utility window [onset − 12, onset + 3] lies before the record. Record rows count the data the model actually saw; ICULOS overstates it for A's late-starting records. S2 contains every patient with first positive ICULOS ≤ 6. |
| Q5 | Class weights | **None.** Both models are trained on unweighted log-loss. Imbalance is handled by the utility-optimal threshold and by imbalance-aware metrics. | Weights distort probabilities. Calibration is a headline outcome (H1), and Phase 4 recalibration needs a starting point that is calibrated internally. |

**H1 criterion (pre-specified in 0017; evaluated on the primary cohort, test20, for each direction separately).** **LightGBM is the primary model for the verdict; LR is secondary; rule baselines are not applicable** (they have no calibration). For the imported model in direction A→B (local model: the same model type trained on B, B→B on B-test), and likewise for B→A, **H1 is supported** if all of the following hold:
- (a) the imported model's calibration intercept CI excludes 0, **or** its calibration slope CI excludes 1;
- (b) on a measure that meets (a), the imported model's point estimate is further from ideal than the local model's on the same patients. Distance from ideal is |intercept| or |slope − 1|. The paired-bootstrap CI of the distance difference is reported alongside;
- (c) the imported-vs-local AUROC loss (local − imported, point estimate) is < 0.05.

The result per direction is "supported" or "not supported", with each of (a), (b) and (c) shown. S1 and S2 verdicts are reported as sensitivity only.

**Proposed without a separate question (challenge at review):**
- **Early stopping (LightGBM, on log-loss):** an inner 10% patient split inside the training folds of each CV round, stratified by `septic_patient`, seed 2027. The held-out fold is never used for early stopping, so its out-of-fold (OOF) predictions are honest for both model selection and threshold selection.
- **Final refit:** on the full 80%, with `n_estimators` = median best iteration over the 5 folds.
- **Model selection (both models):** mean per-fold OOF **log-loss**. AUPRC and AUROC are still computed and reported in `cv_summary.csv`, but they do not decide anything.
- **Threshold:** OOF scores are **cast to float32 first** (the dtype predictions are saved in). The threshold then maximises normalised utility over every distinct score plus **"never alert"** (τ = +∞, utility 0), with the rule "alert if score ≥ τ".
- **Rule baselines:** `score__sirs` (0–4) and `score__qsofa_partial` (0–2) as risk scores. Each threshold is chosen by utility on the training hospital's whole 80% (nothing is fitted, so no CV is needed). Calibration metrics are reported as not applicable.
- **Bootstrap:** simple resampling of patients with replacement (not stratified), B = 1,000 for the final run and B = 50 for the development run, percentile CIs. The same patient draws are reused for every model on a test set, which makes model-vs-model differences paired automatically.
- **Outputs that contain patient rows** (OOF and test predictions) go to `data/processed/predictions/`, which is gitignored (constraint 9). Frozen configurations (JSON, no patient data) and metric tables are committed.

## Global Constraints

- **No leakage of test data.** Tuning, early stopping, model selection, imputation, scaling and threshold selection use only the training hospital's `split == "train"` patients. Test sets (`split == "test"`) and the whole other hospital are scored **once**, by `src/final_eval.py`, after `results/frozen/` is complete (constraints 4–5).
- **No scored patient may be in the scoring model's training set.** "Whole" scoring applies only to the other hospital. The training IDs are rebuilt from `splits.parquet`, verified against the sha256 in the frozen JSON, then checked for overlap. **No patient IDs are written to committed files**; frozen JSON stores only the hash.
- **Split by patient:** all CV, inner early-stopping splits and bootstrap resampling are at patient level (constraint 2).
- **Features:** `select_features(columns)` with the default `drop_groups=("time",)` gives 190 columns. `septic_patient`, `onset_iculos` and `positive_at_entry` are never features.
- **Utility:** constants dt_early = −12, dt_optimal = −6, dt_late = 3, max_u_tp = 1, min_u_fn = −2, u_fp = −0.05, u_tn = 0. Time is `ICULOS − onset_iculos` (decision 0004).
- **Official reference:** `evaluate_sepsis_score.py` from github.com/physionetchallenges/evaluation-2019, commit `467c49b514542be7a4a0bafe40fa2c3b064dda2e`, BSD-2-Clause, vendored with its `LICENSE.txt` in `tests/reference/`.
- **Uncertainty:** 95% percentile CIs from patient-level bootstrap, B = 1,000. Paired bootstrap for differences on the same test patients; independent resampling for differences across test sets.
- **Scores** are float32 everywhere: in OOF threshold selection, in saved predictions and in alerts.
- **Development run:** only pass/fail checks, runtime and memory are shown. Changes after it are allowed for bugs or runtime only.
- **Out of scope (Phase 4):** SHAP, recalibration, pooled A+B training, ablations, XGBoost.
- **Config:** `SEED = 2027`; new paths and constants live in `src/config.py`.
- **Commits:** after each task, once `pytest -q` passes: `Phase 3 Task N: <summary>`. Stage files by name; never commit `data/` or `models/`; never push.
- Not a diagnostic tool; English only.

## Review Focus

1. **Records that start late or are positive at the first row:** utility must equal the official code, which works on row index. Tested in Task 2 with ICULOS starting at 50 and a first-row positive.
2. **Tied scores at the threshold** (integer rule scores, repeated LightGBM leaf values): the threshold sweep must equal brute force `score ≥ τ` at every τ, including "never alert". Tested in Task 2.
3. **A column that is entirely NaN in the training hospital but observed at the other** (EtCO2 is absent in A): the A-trained LR pipeline must fit and predict on B without error, with the same number of output columns. Tested in Task 5.
4. **A bootstrap resample with no septic patient** (possible in small development subsamples): AUROC and AUPRC give NaN for that replicate, CIs use the valid replicates, and the number of invalid replicates is reported. Tested in Task 4.
5. **Paired differences on mismatched frames:** if two prediction frames do not have identical `(patient_id, ICULOS)` order, the call must raise instead of silently misaligning rows. Tested in Task 4.

---

### Task 1: Decision records and doc updates (only after Tony approves this plan)

**Files:**
- Create: `docs/decisions/0013-external-test-set-and-rq1-contrasts.md` (Q1, Q1b). "Whole" applies to external cells only.
- Create: `docs/decisions/0014-phase3-models.md`: LightGBM settings, LR pipeline with the C grid, the edge flag and convergence-as-error (confirms 0012), rule baselines, no class weights (Q2, Q3, Q5).
- Create: `docs/decisions/0015-tuning-threshold-freeze-protocol.md`:
  - training-80%-only tuning;
  - log-loss for early stopping and selection;
  - inner early-stopping split;
  - float32 OOF threshold with "never alert";
  - refit rule;
  - `results/frozen/`;
  - development-run rules (training patients only; pass/fail checks, runtime and memory only; post-run changes for bugs or runtime only);
  - test scored once; `--force` requires a written reason.
- Create: `docs/decisions/0016-early-septic-sensitivity-cohorts.md`: S1/S2 as in Q4, with the counts above and the boundary (row index 5 excluded, 6 kept). Both contrasts are computed per cohort, with the note that prevalence changes. Refines 0005.
- Create: `docs/decisions/0017-evaluation-metrics-and-bootstrap.md`:
  - metric definitions (Task 3);
  - utility validation against the official code;
  - paired and unpaired bootstrap;
  - **AUROC as the primary RQ1 contrast metric, all others secondary**;
  - **the H1 criterion verbatim from this plan**, evaluated per direction.
- Modify:
  - `docs/decisions/0005-…`, `0012-…`: add links "refined by 0016" and "confirmed by 0014".
  - `docs/data.md`: pitfall 4 says "no class weights; see 0014".
  - `docs/evaluation.md`: external test definition, contrasts, primary metric, H1 criterion, alert definitions, output format below.
  - `docs/project-brief.md`:
    - **RQ1 (§4):** define both contrasts, the primary imported vs local (paired) and the secondary same-model drop (unpaired), with AUROC as the primary metric;
    - **H1 (§5):** link to the 0017 criterion;
    - **§6.2:** replace "decide and log" with a link to 0013.
- Copy this plan to `docs/superpowers/plans/2026-12-15-phase3-models-evaluation.md`; link everything from `docs/devlog/2026-12-15.md`.

- [ ] Write the five notes from `docs/decisions/_template.md`, status `accepted`, with options, the decision and the reasoning, as in the tables above.
- [ ] Update the docs listed above; check that the frontmatter `updated:` dates and `[[wikilinks]]` resolve.
- [ ] `pytest -q` passes (no code change); commit `Phase 3 Task 1: decisions 0013–0017 and Phase 3 plan`.

### Task 2: Utility score validated against the official code

**Files:**
- Create: `tests/reference/evaluate_sepsis_score.py` and `tests/reference/LICENSE.txt` (verbatim at commit `467c49b`; header comment giving source URL and commit), `tests/reference/__init__.py`
- Create: `src/utility.py`; Test: `tests/test_utility.py`
- Modify: `src/config.py` (add `UTILITY = dict(dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1.0, min_u_fn=-2.0, u_fp=-0.05, u_tn=0.0)`)

**Interfaces (produces):**
- `row_utilities(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]`: `(u_pos, u_neg)` per row, i.e. the utility if this row is predicted positive or negative. Needs `ICULOS`, `onset_iculos` (NaN = non-septic). Vectorised.
- `patient_utilities(meta: pd.DataFrame, alert: np.ndarray) -> pd.DataFrame`: one row per patient, columns `observed, best, inaction` (best = alerts exactly when `ICULOS − onset_iculos ∈ [−12, 3]`).
- `normalized_utility(per_patient: pd.DataFrame, weights: np.ndarray | None = None) -> float`: `(Σw·obs − Σw·inact) / (Σw·best − Σw·inact)`; returns **NaN when the denominator is 0** (e.g. an all-non-septic cohort).
- `utility_curve(meta, scores: np.ndarray[float32]) -> tuple[np.ndarray, np.ndarray]`: (thresholds, normalised utility at "score ≥ τ") for every distinct float32 score **plus τ = +∞ ("never alert", utility 0)**. Uses a sort and a cumulative sum over `u_pos − u_neg`, without looping over thresholds. Raises `TypeError` if the scores are not float32.
- `utility_curve` also returns the **unnormalised** total utility Σ observed at each τ (signature: `-> tuple[np.ndarray, np.ndarray, np.ndarray]` = thresholds, normalised, unnormalised).
- `best_threshold(meta, scores) -> float`: argmax of the **unnormalised** utility (identical argmax when the denominator is positive; no division by zero on an all-non-septic cohort). Ties go to the higher τ (fewer alerts), so "never alert" wins a tie. Returns `math.inf` for never alert; frozen JSON stores it as `null` with `"never_alert": true`.

- [ ] **Write the failing tests**
  - `test_matches_official_per_patient`: 300 synthetic patients with a fixed seed and random alerts. Lengths 8–60; septic and non-septic; first-row positive; ICULOS starting at 1 and at 50. For each patient, `patient_utilities(...).observed` equals `compute_prediction_utility(labels, preds)` (abs tol 1e-9).
  - `test_matches_official_normalized`: write the same patients as `.psv` label and prediction files in `tmp_path`; `evaluate_sepsis_score(label_dir, pred_dir)[-1]` equals `normalized_utility` (tol 1e-9).
  - `test_matches_official_real_patients`: 30 real patients from `hourly.parquet` (15 septic, seed 2027); skipped if the data are missing; same assertion.
  - `test_best_is_one_inaction_is_zero`.
  - `test_curve_equals_bruteforce_with_ties`: integer scores 0–4 and float32 scores with repeats. At every returned finite τ, the curve value equals `normalized_utility(patient_utilities(meta, scores >= τ))`.
  - `test_curve_includes_never_alert`: the last point is (+∞, normalised 0.0, unnormalised 0.0). On a cohort of only non-septic patients, `best_threshold` returns `inf` without a warning or division by zero.
  - `test_normalized_utility_nan_when_denominator_zero`: an all-non-septic cohort gives NaN.
  - `test_float64_scores_rejected`.
- [ ] Run `pytest tests/test_utility.py -v` → FAIL (module missing).
- [ ] Vendor the reference files; implement `src/utility.py`.
- [ ] Run → PASS; run `pytest -q`; commit `Phase 3 Task 2: utility score validated against official 2019 code`.

### Task 3: Discrimination, calibration and alert metrics

**Files:** Create `src/evaluate.py`; Test: `tests/test_evaluate.py`.

**Interfaces (produces):** every function takes `meta` (the identifier and label columns), `scores`, optional `alert: np.ndarray[bool]`, and optional row `weights` (used by the bootstrap):
- `discrimination(y, scores, w=None) -> dict`: `auroc`, `auprc`, `prevalence` (row level). NaN if only one class is present.
- `calibration(y, p, w=None) -> dict`:
  - `brier`;
  - `cal_intercept`: the calibration-in-the-large intercept from logit(P(y)) = a + logit(p), with the offset fixed;
  - `cal_slope`: the b in logit(P(y)) = a + b·logit(p);
  - `cal_intercept_dist` = |cal_intercept| and `cal_slope_dist` = |cal_slope − 1|, needed for H1 (b).

  The fits use weighted Newton–Raphson in numpy, with p clipped to [1e-6, 1 − 1e-6].
- `reliability_table(y, p, n_bins=10) -> pd.DataFrame`: quantile bins with `mean_pred`, `obs_rate`, `n`.
- `alert_metrics(meta, alert, w=None) -> dict`. Definitions, recorded in 0017:
  - `patient_sensitivity`: septic patients with ≥ 1 alert at `ICULOS − onset ∈ [−12, 3]`.
  - `median_lead_h`: onset − ICULOS of the first such alert, over detected septic patients.
  - `alerts_per_100_pd`: alert episodes (0→1 transitions, including an alert in the first row) per 100 patient-days, with patient-days = rows / 24.
  - `false_alarm_patient_pct`: non-septic patients with ≥ 1 alert.
  - `alert_precision`: row-level P(SepsisLabel = 1 | alert).
- `compute_metrics(meta, scores, threshold, is_probability: bool, w=None) -> dict[str, float]`: all of the above, plus `utility` (from `src.utility`). Calibration is NaN when `is_probability` is False.

- [ ] **Failing tests:**
  - `test_calibration_matches_statsmodels`: intercept and slope equal a statsmodels GLM (Binomial, offset / `freq_weights`) to 1e-6, both unweighted and with integer weights.
  - `test_perfectly_calibrated_slope_one`: y ~ Bernoulli(p), n = 200k, seed 2027; slope within 0.05 of 1 and intercept within 0.05 of 0.
  - `test_alert_metrics_hand_example`: 3 hand-built patients with known episodes, lead time and false alarms.
  - `test_weights_equal_duplication`: integer row weights give the same metrics as physically duplicated rows (AUROC, AUPRC, Brier, utility, alert metrics).
  - `test_single_class_gives_nan`.
- [ ] FAIL → implement → PASS; `pytest -q`; commit `Phase 3 Task 3: evaluation metrics`.

### Task 4: Patient-level bootstrap, paired and unpaired differences

**Files:** Create `src/bootstrap.py`; Test: `tests/test_bootstrap.py`.

**Interfaces (produces):**
- `patient_weight_draws(patient_ids: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]`: for each replicate, row weights equal to the multinomial count of that row's patient, so all rows of a patient share one weight. Deterministic given `seed`.
- `bootstrap_metrics(meta, scores, threshold, is_probability, n_boot, seed) -> pd.DataFrame`: columns `metric, value, ci_low, ci_high, n_valid`.
- `paired_difference(meta, scores_1, scores_2, thr_1, thr_2, prob_1, prob_2, n_boot, seed) -> pd.DataFrame`: the same draws for both models; `metric, diff, ci_low, ci_high, n_valid`. Raises `ValueError` unless both score arrays align with the same `meta`.
- `unpaired_difference(meta_1, scores_1, thr_1, meta_2, scores_2, thr_2, is_probability, n_boot, seed) -> pd.DataFrame`: independent draws per test set (seeds `seed` and `seed + 1`).

- [ ] **Failing tests:**
  - `test_rows_of_a_patient_share_weight`
  - `test_draws_reproducible`
  - `test_paired_identical_models_zero_width`: identical scores give a difference of 0 with `ci_low == ci_high == 0`.
  - `test_ci_contains_point_estimate`
  - `test_no_septic_replicate_is_nan_and_counted`: a 5-patient subsample with 1 septic patient; `n_valid < n_boot`, and the CI is computed from the valid replicates.
  - `test_paired_rejects_misaligned_frames`
- [ ] FAIL → implement → PASS; `pytest -q`; commit `Phase 3 Task 4: patient bootstrap and paired/unpaired differences`.

### Task 5: Model factories

**Files:**
- Create `src/models.py`; Test: `tests/test_models.py`.
- Modify `src/config.py`: `LGBM_THREADS = 8` (provisional; fixed in Task 8), `LGBM_FIXED`, `LGBM_GRID`, `LGBM_N_CONFIGS = 12`, `LR_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)`, `ES_INNER_FRAC = 0.10`, `ES_ROUNDS = 100`, `MAX_TREES = 3000`.

**Config values:**
- `LGBM_FIXED`: objective `binary`, metric `binary_logloss`, learning_rate 0.05, bagging_fraction 0.8, bagging_freq 1, deterministic True, force_row_wise True, seed 2027, num_threads `LGBM_THREADS`, verbose −1, no class weights.
- `LGBM_GRID`: num_leaves {15, 31, 63, 127}, min_child_samples {50, 200, 1000}, feature_fraction {0.5, 0.8, 1.0}, lambda_l2 {0, 1, 10}. 12 configurations drawn with `ParameterSampler(random_state=2027)`.

**Interfaces (produces):**
- `make_logreg(C: float) -> sklearn.pipeline.Pipeline`: SimpleImputer(median, add_indicator=True, keep_empty_features=False) → StandardScaler → LogisticRegression(C, L2, lbfgs, max_iter=2000, no class_weight).
- `fit_logreg(pipe, X, y) -> Pipeline`: fits inside `warnings.catch_warnings()` with `ConvergenceWarning` raised as an error, so the run fails loudly. The fix (for example a larger `max_iter`) is decided and recorded in 0014, not suppressed.
- `make_lgbm(params: dict) -> lightgbm.LGBMClassifier`: `LGBM_FIXED` merged with `params`.
- `lgbm_configs() -> list[dict]`: the 12 sampled configurations.
- `RULES = {"sirs": "score__sirs", "qsofa": "score__qsofa_partial"}`.
- `MODEL_NAMES = ("sirs", "qsofa", "logreg", "lgbm")`.

- [ ] **Failing tests:**
  - `test_logreg_train_allnan_column_predicts_on_other_hospital` (Review Focus 3)
  - `test_logreg_adds_indicators_only_for_train_missing_columns`
  - `test_fit_logreg_convergence_warning_raises`: `max_iter=1` on synthetic data raises `ConvergenceWarning` as an error.
  - `test_lr_c_grid_values`
  - `test_lgbm_deterministic`: two fits on the same synthetic data give identical predictions.
  - `test_lgbm_configs_fixed_and_seeded`
  - `test_no_class_weight`
- [ ] FAIL → implement → PASS; `pytest -q`; commit `Phase 3 Task 5: model factories`.

### Task 6: CV, tuning, threshold selection and freezing (training patients only)

**Files:**
- Create `src/train.py`; Test: `tests/test_train.py`.
- Modify `src/config.py`: `PREDICTIONS_DIR = PROCESSED_DIR / "predictions"`, `MODELS_DIR = ROOT / "models"`, `FROZEN_DIR = ROOT / "results" / "frozen"`, `DEV_DIR = ROOT / "results" / "dev"`.
- Modify `.gitignore`: add `results/dev/`.

**Interfaces:**
- Consumes `select_features`, `make_*`, `fit_logreg`, `best_threshold`, `compute_metrics`, `reliability_table`.
- Produces:
  - `load_design(hospital: str, which: Literal["train", "test", "all"], patients: set[str] | None = None) -> tuple[np.ndarray, pd.DataFrame]`: an X float32 matrix and a meta frame (8 ID columns plus `split`, `fold`), sorted by patient and hour.
  - `inner_es_patients(meta, frac, seed) -> np.ndarray[bool]`
  - `cv_oof(model_name, params, X, meta, folds) -> tuple[np.ndarray, list[int]]`: OOF scores as float32, and best iterations.
  - `tune_and_freeze(model_name, hospital, dev: bool = False) -> dict`
  - `python -m src.train [--dev] [--models ...] [--hospitals ...]`

**Behaviour:**
- **Rules:** threshold by `best_threshold` on the whole 80%; no CV.
- **LR:** OOF over the 5 folds for each C. Choose the C with the lowest mean fold log-loss; `at_grid_edge = C in {1e-4, 1}` is recorded and printed. Threshold from pooled float32 OOF; refit on the 80%.
- **LightGBM:** for each configuration, OOF over the 5 folds with early stopping on log-loss over the inner 10% split. Choose the lowest mean fold log-loss; threshold from pooled float32 OOF; refit on the 80% with the median best iteration.
- **Writes:**
  - `models/<model>_<hosp>.{txt,joblib}`
  - `results/frozen/<model>_<hosp>.json`: params, threshold (or `null` + `never_alert`), n_iter, `at_grid_edge`, feature list, OOF metrics (log-loss, AUROC, AUPRC, utility, cal intercept and slope), `train_ids_sha256` (sha256 of the sorted, newline-joined training patient IDs; the IDs themselves are never written), git commit, sha256 of the two parquet files
  - `data/processed/predictions/oof_<model>_<hosp>.parquet`
  - `results/tables/cv_summary.csv`: model, hospital, config id, mean/sd fold log-loss, AUROC, AUPRC, chosen flag, at_grid_edge
  - `results/tables/oof_reliability_<model>_<hosp>.csv`
- **Dev mode:** uses a random 20% of training patients per hospital (seed 2027). Fold 4 serves as the test stand-in and folds 0–3 as CV. Two LightGBM configurations, C ∈ {0.1}. Writes under `results/dev/` and `data/processed/predictions/dev/`.

- [ ] **Failing tests** (synthetic features and splits written to `tmp_path`, with config paths monkeypatched):
  - `test_train_mode_never_loads_test_patients`
  - `test_dev_mode_never_loads_test_patients`
  - `test_inner_es_split_is_patient_level_and_disjoint_from_heldout_fold`
  - `test_oof_covers_every_training_row_once`
  - `test_selection_uses_logloss`: on a constructed case where log-loss and AUPRC disagree, the lower log-loss configuration is chosen.
  - `test_grid_edge_flagged`
  - `test_frozen_json_has_required_keys`
  - `test_threshold_from_float32_oof_not_refit`: the frozen threshold equals `best_threshold` on the saved float32 OOF scores, and `oof >= threshold` reproduces the saved OOF alerts exactly.
- [ ] FAIL → implement → PASS; `pytest -q`; commit `Phase 3 Task 6: CV tuning, OOF threshold and freezing`.

### Task 7: The single final evaluation runner

**Files:** Create `src/final_eval.py`; Test: `tests/test_final_eval.py`.

**Interfaces:**
- Consumes `load_design`, the frozen artifacts, `bootstrap_metrics`, `paired_difference`, `unpaired_difference`, `reliability_table`.
- Produces:
  - `python -m src.final_eval [--dev] [--n-boot N] [--force --reason "<text>"]`
  - `cohort_mask(meta, cohort: Literal["all", "S1", "S2"]) -> np.ndarray[bool]`
  - `h1_verdict(metrics: pd.DataFrame, differences: pd.DataFrame) -> pd.DataFrame`
  - `dev_checks(dev_dir) -> pd.DataFrame` (columns `check, passed`)

**Behaviour:**
1. Refuse to run unless `results/frozen/` holds all 4 models × 2 hospitals and their sha256 values match the current parquet files.
2. Score each frozen model on:
   - its own hospital's test 20% (internal cell, test20 only);
   - the other hospital's test 20%;
   - the whole other hospital (external cells only; never the training hospital's "whole").

   **Before scoring:** rebuild the model's training IDs from `splits.parquet` (`hospital == train_hosp` and `split == "train"`), verify their sha256 equals `train_ids_sha256` in the frozen JSON (raise on mismatch), then assert that no scored patient ID is in that set (raise on overlap). Function: `training_ids(splits, train_hosp, expected_sha256) -> set[str]`. Save `data/processed/predictions/test_<model>_<train>.parquet` with the 8 ID columns plus `split`, `score` (float32), `alert` (bool), `test_set` (`test20` or `whole`).
3. Write `results/tables/metrics_<model>.csv` with columns `model, train_hosp, test_hosp, test_set, cohort (all/S1/S2), setting (internal/external), metric, value, ci_low, ci_high, n_valid, n_patients, n_septic, prevalence`. S1 and S2 are computed for test20.
4. Write `results/tables/differences.csv` with columns `model, contrast (imported_vs_local | same_model_drop | model_vs_model), direction, cohort (all/S1/S2), metric, diff, ci_low, ci_high, n_valid, paired, primary_metric (True for AUROC in the RQ1 contrasts)`:
   - imported vs local: paired, per model, per direction, **per cohort**;
   - same-model drop: unpaired, per model, per direction, **per cohort**;
   - LightGBM vs LR and LightGBM vs the better rule (the rule with the higher utility on the training hospital's 80%): paired, per cell, cohort `all`.

   The metrics include `cal_intercept_dist` and `cal_slope_dist`.
5. Write `results/tables/h1_verdict.csv` with columns `model, primary_model, direction, cohort, criterion_a, a_measure, criterion_b, criterion_c, auroc_loss, supported`, using the 0017 rule, for `lgbm` (primary) and `logreg` (secondary) only. Primary verdict: lgbm, cohort `all`; LR and S1/S2 as secondary/sensitivity.
6. Write `results/tables/reliability_<model>.csv`.
7. Write `results/frozen/final_eval_run.json`: a list of runs with timestamp, git commit, n_boot and `reason`. If a run is already recorded, the runner refuses to start unless it gets `--force` **with a non-empty `--reason`**. The reason is appended to the JSON and printed, and the agent copies it into that day's devlog in the same session (a step of the protocol in 0015).

**Recomputation without retraining:** `recompute_metrics(pred_path, ...)` rebuilds every table from the saved predictions alone.

**Dev mode** writes everything to `results/dev/` but **prints only `dev_checks`**: every expected table and cell is present, values are finite and in range, the scored and training patient sets are disjoint, no `split == "test"` patient was loaded, and the H1 table built. It prints no metric values.

- [ ] **Failing tests** (synthetic frozen artifacts in `tmp_path`):
  - `test_refuses_without_complete_frozen_set`
  - `test_refuses_on_parquet_hash_mismatch`
  - `test_no_scored_patient_in_models_training_set`: for every model × training hospital, the IDs in the saved predictions do not overlap the training IDs rebuilt from `splits.parquet`. Also: a planted overlap makes the runner raise.
  - `test_training_ids_hash_mismatch_raises`: a changed `splits.parquet` (one ID swapped) no longer matches `train_ids_sha256`, and the runner raises.
  - `test_no_patient_ids_in_committed_outputs`: no file under `results/` written by the runner contains any patient ID string.
  - `test_whole_only_for_external_cells`
  - `test_refuses_rerun_without_force`
  - `test_force_requires_reason`: `--force` without a reason, or with an empty one, raises.
  - `test_force_reason_logged`: the reason appears in `final_eval_run.json`.
  - `test_s1_s2_remove_only_flagged_septic_patients`
  - `test_s2_boundary_row5_excluded_row6_kept`: a septic patient whose first positive row index is 5 is excluded; one at 6 is kept.
  - `test_differences_have_all_cohorts_for_both_contrasts`
  - `test_h1_verdict_rule`: hand-made tables covering each pass/fail combination of (a), (b) and (c), including a case where the slope meets (a) but (b) fails on the slope while the intercept passes both.
  - `test_h1_verdict_models`: rows only for `lgbm` (primary_model True) and `logreg` (False); no rule-baseline rows.
  - `test_saved_predictions_reproduce_alerts`: `score >= frozen threshold` equals the saved `alert`, including a never-alert model.
  - `test_recompute_from_predictions_matches_run`
  - `test_dev_mode_uses_fold4_standin_only_and_prints_checks_only`
- [ ] FAIL → implement → PASS; `pytest -q`; commit `Phase 3 Task 7: final evaluation runner, contrasts and H1 verdict`.

### Task 8: End-to-end development run on a subsample (no test patients)

Only pass/fail checks, runtime and memory are reported. No metric values, external results or contrasts are shown. Any change after this run must be justified by a bug or by runtime, and is noted in the devlog.

- [ ] Run `python -m src.train --dev`, then `python -m src.final_eval --dev --n-boot 50` under `/usr/bin/time -l`. Report wall time and peak memory per step, and the `dev_checks` table (pass/fail only).
- [ ] **LightGBM threads:** time one fit (the middle grid configuration, fixed `n_estimators = 300`, no early stopping) on the dev data at `num_threads` = 4 and 8. Set `LGBM_THREADS` to the faster count in `src/config.py` before Task 9 (a runtime change). The predictions are deterministic only for a fixed count, so the count never changes after the freeze.
- [ ] **LR timing and convergence:** time one `fit_logreg(make_logreg(C=1.0), ...)` on the dev data (the least regularised grid value, the most likely not to converge). It must converge (no `ConvergenceWarning`); if it does not, resolve it as a bug and record the fix in 0014. Use the time in the runtime estimate.
- [ ] **Bootstrap timing:** time `bootstrap_metrics` with 20 replicates on a frame the size of the whole other hospital (the meta of B's 80% training patients, about 600k rows, with random float32 scores; runtime does not depend on score values), and on a test20-sized frame (one CV fold). Do the same for `paired_difference`.
- [ ] **Runtime estimate for the full run:** tuning (12 LightGBM configurations × 5 folds × 2 hospitals; 5 C values × 5 folds × 2) **plus** the final evaluation: 1,000 replicates × every (model × cell × test set × cohort) metric row and every difference row. If the total exceeds about 4 h, show Tony options (for example fewer grid configurations, or B = 1,000 for test20 but fewer for whole) **before** the full run; any change requires an amended note 0015.
- [ ] Commit only code fixes and the thread setting, as `Phase 3 Task 8: dev-run fixes and thread count`.
- [ ] **Code review:** run `/code-review` on the Phase 3 diff (Tasks 2–8). Fix the confirmed findings, with `pytest -q` passing, and commit as `Phase 3 Task 8: code-review fixes`.
- [ ] **Stop.** Report the dev checks, runtime table, memory and the review outcome to Tony, and wait for the go-ahead before Task 9.

### Task 9: Full tuning and freeze (training hospitals only)

- [ ] Run `python -m src.train` for all models and both hospitals.
- [ ] Commit `results/frozen/*.json`, `results/tables/cv_summary.csv` and `results/tables/oof_reliability_*.csv`: `Phase 3 Task 9: frozen models and thresholds`.
- [ ] **Checkpoint for Tony:**
  - the chosen configurations and any C at the grid edge (with the resolution);
  - any convergence problems and how they were resolved;
  - thresholds (including any never-alert);
  - OOF log-loss, AUROC, AUPRC and utility;
  - **OOF calibration** (intercept, slope, reliability table) per model and hospital.

  These are training-hospital OOF results only. The test sets stay unscored until Tony confirms the freeze.

### Task 10: The single test-set evaluation and docs

- [ ] Run `python -m src.final_eval --n-boot 1000` exactly once.
- [ ] Commit the `results/tables/metrics_*.csv`, `differences.csv`, `h1_verdict.csv` and `reliability_*.csv` tables and `results/frozen/final_eval_run.json`: `Phase 3 Task 10: validation matrix, RQ1 contrasts and H1 verdict`.
- [ ] Update:
  - `docs/data.md`: predictions and frozen-artifact contracts
  - `docs/evaluation.md`: output format as built
  - `docs/roadmap.md`: tick Phase 3
  - devlog: the numbers exactly as produced, the H1 verdict per direction as computed, and the prevalence per cohort next to any AUPRC comparison
- [ ] Light check of docs and results only (no full code review; that ran after Task 8): every table listed in Verification exists, doc links resolve, no patient IDs in committed files.

## Verification

- `pytest -q` passes after every task. The suite now includes the official-code utility tests, which compare against the vendored reference at commit `467c49b`.
- Task 8: the development run completes end to end using only training patients; `dev_checks` all pass; the runtime estimate includes the 1,000-replicate bootstrap; `LGBM_THREADS` is fixed.
- Task 10 is done when:
  - `metrics_<model>.csv` exists for sirs, qsofa, logreg and lgbm, with CIs, for:
    - internal cells (A→A, B→B): test20 × {all, S1, S2};
    - external cells (A→B, B→A): test20 × {all, S1, S2}, plus whole × all;
  - no scored patient is in the scoring model's training set (asserted at run time and tested);
  - `differences.csv` holds both RQ1 contrasts for every cohort, with AUROC marked as primary;
  - `h1_verdict.csv` gives a verdict per direction for lgbm (primary) and logreg (secondary);
  - `recompute_metrics` reproduces every table from the saved predictions.

## Execution

**Native** (inline), chosen by Tony. Start with Task 1, commit after each task, and **stop after Task 8 (including its code review)** for Tony's go-ahead. Task 9 has a second checkpoint before any test set is scored.

**Task 1 must also record the approval amendments** in the decision notes: 0015 (code review after Task 8; training-ID rebuild and hash check; no patient IDs in committed files; best_threshold on unnormalised utility), 0017 (H1: LightGBM primary, LR secondary, rules not applicable; `model` column in `h1_verdict.csv`; normalized_utility NaN when the denominator is 0).
