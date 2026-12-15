---
title: Phase 2 plan — features & splits
type: plan
date: 2026-12-15
status: approved (2026-12-15, with Tony's additions)
agent: claude-code
tags: [plan, phase2, features, splits]
---

# Phase 2 — Features & Splits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `data/processed/hourly.parquet` into a leakage-free hourly feature matrix for hospitals A and B, plus fixed patient-level train/test splits and CV folds.

**Architecture:** `src/clean.py` applies fixed (not data-fitted) cleaning rules. `src/features.py` builds past-only features per patient with vectorised group operations, and `src/splits.py` assigns splits on the one-row-per-patient table. Outputs go to `data/processed/features.parquet` and `data/processed/splits.parquet`. `tests/test_no_leakage.py` checks that the features at hour *t* do not change when future rows are deleted or perturbed.

**Tech Stack:** Python ≥ 3.12, pandas 3.1, numpy 2.5, scikit-learn 1.10, pytest; exact versions in `requirements-lock.txt`.

**Spec:** [[project-brief]] §6.2 and §6.4, [[roadmap]] Phase 2, [[AGENTS]] hard constraints, [[devlog/2026-12-15]] Phase 1 findings.

## Global Constraints

- **No future leakage:** features at hour *t* use only that patient's rows with ICULOS ≤ *t*. No backward fill, centred windows or whole-stay statistics (AGENTS constraint 1).
- **Split by patient, never by row** (constraint 2).
- **No fitted preprocessing in Phase 2:** cleaning uses fixed rules, and imputation and scaling are fitted inside the Phase 3 model pipelines on training folds only (constraints 4–5).
- **Configuration:** `SEED = 2027`; every path, range and variable list lives in `src/config.py`.
- **Types:** feature columns are float32. Identifier and label columns keep the dtypes from `hourly.parquet`.
- **Whole-stay columns** (`septic_patient`, `onset_iculos`, `positive_at_entry`) are never features.
- **Feature names:** `<source>__<stat>`, with a double underscore because source names such as `Bilirubin_direct` contain one.
- **Commits:** after each task, once `pytest -q` passes, commit locally as `Phase 2 Task M: <summary>`; never commit `data/`; never push ([[decisions/0011-commit-after-each-plan-task]]).
- **Language:** English in code, comments and docs.

## Decisions (approved 2026-12-15)

Notes: [[decisions/0006-exclude-iculos-time-features]] (D1), [[decisions/0007-cleaning-rules]] (D2), [[decisions/0008-calcium-unit-mix]] (D3), [[decisions/0009-icu-unit-encoding]] (D4), [[decisions/0010-patient-splits]] (D5). Tony's additions: D1 is a brief change and ICULOS becomes a Phase 4 ablation; D3 applies to both hospitals, plus an A→B sensitivity analysis with uncorrected Calcium; D4 puts `unit__unknown` in the `measurement` ablation group; D5 uses StratifiedGroupKFold.

| # | Decision | Recommendation | Evidence / reason |
|---|---|---|---|
| D1 → 0006 | **Time features** (the record-length shortcut) | Leave ICULOS out of the default feature set and keep it as an ablation in Phase 4. Cap `hours_since` at 48 h. Count measurements over the **last 24 h** instead of cumulatively. | The positive-row rate is 1–4% up to ICULOS 60 and **about 14% (A) / 8–9% (B) after 60**, because non-septic records stop at about 60 h. Both hospitals were cut the same way, so the shortcut would carry over to the other hospital and **hide part of the external drop** we are trying to measure. |
| D2 → 0007 | **Cleaning rules** | Values impossible for the stated unit become NaN; nothing is clipped. Ranges: Temp 25–45 °C; FiO2 0.20–1.00; BaseExcess −40 to 40; HCO3 ≥ 2; Calcium 4–20 mg/dL; Resp ≤ 80. Age is capped at 89 in both hospitals. Assay and threshold differences (TroponinI, PTT caps) stay as they are and are reported. | Affected rows: FiO2 outside [0.20, 1] A ≈ 270 / B ≈ 74 (values such as 0.02–0.06 look like litres/min); Temp 4 / 2; BaseExcess 3 / 0; HCO3 < 2: 2 / 0; Resp > 80: 0 / 50; Age > 89: 0 / 14,978 rows (A is already capped at 89 for de-identification). |
| D3 → 0008 | **B's low Calcium cluster** | Set Calcium < 4 mg/dL to NaN (covered by D2's range). | 9,974 of B's 52,013 Calcium values (19%) are < 4, median 1.17, which matches **ionized calcium in mmol/L**; A has 7. An A-trained model would read these as severe hypocalcaemia. The report will name this as an example of a hidden unit mix. |
| D4 → 0009 | **ICU unit encoding** | Three flags: `unit__micu`, `unit__sicu`, `unit__unknown`. | Unit1 and Unit2 are complementary and missing as a block for 47% (A) / 30% (B) of patients, so "unknown" is a real category and also a hospital fingerprint. |
| D5 → 0010 | **Splits** | Per hospital, 80/20 by patient, stratified by `septic_patient`; 5-fold stratified CV on the 80%; all with seed 2027. | Follows brief §6.2. Splitting the one-row-per-patient table makes it a group split by construction. It supports both Phase 3 options for the external test set (whole other hospital, or that hospital's 20%). |

## Feature set (fixed by this plan)

All features are computed per patient, in ICULOS order, using rows with ICULOS ≤ *t* only. Rows are contiguous (no ICULOS gaps, verified), so a window of *w* rows is exactly (t−w, t].

| Group | Columns | Count |
|---|---|---|
| `last` | `<var>__last`: last observed value (forward fill within patient) for the 34 vitals and labs | 34 |
| `measurement` | `<var>__hours_since` = ICULOS − ICULOS of last observation, capped at 48, NaN if never observed; `<var>__count24h` = observations in the last 24 rows; `unit__unknown` (D4) | 69 |
| `rolling` | for 8 vitals × windows 6 h and 12 h: `__mean`, `__min`, `__max`, `__std`, `__slope` over **observed** values in the window, e.g. `HR__slope6h` | 80 |
| `static` | `Age` (capped at 89), `Gender`, `HospAdmTime`, `unit__micu`, `unit__sicu` | 5 |
| `score` | `score__shock_index` = HR__last / SBP__last; `score__sirs` (0–4); `score__qsofa_partial` (0–2) | 3 |
| `time` | `ICULOS`, kept for the Phase 4 ablation and **excluded by default** (D1) | 1 |

- **Std and slope:** std needs ≥ 2 observations. Slope is the least-squares slope against ICULOS, also needing ≥ 2 observations: `(nΣtx − ΣtΣx) / (nΣt² − (Σt)²)`, built from rolling sums of the observed points only.
- **SIRS:** one point each for Temp > 38 or < 36; HR > 90; Resp > 20 or PaCO2 < 32; WBC > 12 or < 4. It uses the `__last` values, and a missing component counts as 0.
- **Partial qSOFA:** one point each for Resp ≥ 22 and SBP ≤ 100. Mentation (GCS) is not in the data.

## Review Focus

1. **Patient boundaries:** forward fill, rolling windows and counts must never carry values from one patient into the next row of the concatenated frame. This is tested with two adjacent synthetic patients (Task 2).
2. **Record starting late (ICULOS 5 at row 0):** `hours_since` and windows must use rows, not ICULOS − 1. Tested in Task 2.
3. **A variable never measured in a hospital** (EtCO2 in A): all its features are NaN, with no crash or warning. Tested in Task 3.
4. **A one-row patient and a window with a single observation:** std and slope are NaN, not 0 or inf. Tested in Task 3.
5. **SBP = 0 or missing in the shock index:** the result is NaN, not inf. Tested in Task 4.

---

### Task 1: Cleaning rules

**Files:**
- Modify: `src/config.py` (add `PLAUSIBLE_RANGES`, `AGE_CAP = 89`)
- Create: `src/clean.py`
- Test: `tests/test_clean.py`

**Interfaces:**
- Produces: `clean(df: pd.DataFrame, skip: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]`. It returns the cleaned copy and a report with columns `variable, hospital, n_set_nan, n_capped`. Variables in `skip` are left untouched; the D3 sensitivity analysis uses `skip=("Calcium",)`. `PLAUSIBLE_RANGES: dict[str, tuple[float | None, float | None]]` contains exactly the D2 ranges, with inclusive bounds.

- [x] **Step 1: Write the failing tests** in `tests/test_clean.py`:
  - `test_values_outside_range_become_nan`: Temp [37.0, 50.0, 20.0] → [37.0, NaN, NaN].
  - `test_bounds_are_inclusive`: FiO2 [0.20, 1.00] stays unchanged.
  - `test_ionized_calcium_cluster_becomes_nan`: Calcium [1.17, 8.4] → [NaN, 8.4].
  - `test_age_capped_at_89`: Age [95.0, 60.0] → [89.0, 60.0].
  - `test_report_counts_per_hospital`: with 2 bad Temp rows in B, the report row (Temp, B) has n_set_nan == 2.
  - `test_input_frame_not_modified`.
  - `test_skip_leaves_variable_uncorrected`: `clean(df, skip=("Calcium",))` keeps Calcium [1.17, 8.4] as it is and still cleans Temp.
- [x] **Step 2:** Run `.venv/bin/python -m pytest tests/test_clean.py -q`. Expected: fails with ImportError.
- [x] **Step 3:** Implement `clean` with a vectorised mask per variable in `PLAUSIBLE_RANGES` and `Age.clip(upper=AGE_CAP)`.
- [x] **Step 4:** Run `.venv/bin/python -m pytest -q`. Expected: all pass.
- [x] **Step 5:** Run `clean` on the real `hourly.parquet`, write `results/tables/cleaning_report.csv`, and add the counts to [[decisions/0007-cleaning-rules]] and [[decisions/0008-calcium-unit-mix]].

### Task 2: Last values and measurement features, with the leakage harness

**Files:**
- Create: `src/features.py`
- Create: `tests/test_no_leakage.py`, `tests/test_features.py`

**Interfaces:**
- Consumes: the cleaned hourly frame from Task 1, sorted by `patient_id, hour`.
- Produces:
  - `last_values(df) -> DataFrame` (34 `__last` columns)
  - `measurement_features(df) -> DataFrame` (34 `__hours_since` and 34 `__count24h` columns)
  - Both are row-aligned with `df.index` and float32.
  - `HOURS_SINCE_CAP = 48` and `COUNT_WINDOW = 24` in `src/config.py`.
  - Test helper `assert_no_future_leak(fn, patient_df, t)` in `tests/test_no_leakage.py`.

- [x] **Step 1: Write the failing tests:**
  - **Leakage harness:** `assert_no_future_leak` (a) runs `fn` on the full patient and on the rows with ICULOS ≤ t, then asserts the rows with ICULOS ≤ t are equal, counting NaN as equal; (b) replaces every measured value with ICULOS > t by random numbers or NaN, then asserts the same. `test_last_values_no_leak` and `test_measurement_features_no_leak` apply it to 20 synthetic patients (seeded random NaN patterns, record starts 1 to 10) at every t.
  - `test_ffill_does_not_cross_patients`: patient 1's last HR is 100, patient 2's first HR is NaN, so patient 2's `HR__last` is NaN.
  - `test_hours_since_uses_iculos_and_caps_at_48`: HR is observed at ICULOS 5 only, record runs 5..60. `HR__hours_since` at ICULOS 5 is 0, at ICULOS 30 is 25, at ICULOS 60 is 48 (capped).
  - `test_hours_since_nan_before_first_observation`.
  - `test_count24h_counts_last_24_rows`: HR observed every row for 30 rows gives a count of 24 at row 30, and 5 at row 5.
- [x] **Step 2:** Run `.venv/bin/python -m pytest tests/test_features.py tests/test_no_leakage.py -q`. Expected: fails with ImportError.
- [x] **Step 3:** Implement with `groupby("patient_id").ffill()` and `groupby(...).rolling(24, min_periods=1).count()`. *Done with a per-patient cumulative count minus the same count shifted 24 rows (equivalent, vectorised). An extra test, `test_count24h_does_not_cross_patients`, was added after a mutation check showed an ungrouped shift was not caught.* For `hours_since`, forward-fill ICULOS where the value is observed, then take `ICULOS − ffilled_ICULOS`.
- [x] **Step 4:** Run `.venv/bin/python -m pytest -q`. Expected: all pass.

### Task 3: Rolling vital-sign statistics

**Files:**
- Modify: `src/features.py`, `tests/test_features.py`, `tests/test_no_leakage.py`

**Interfaces:**
- Produces: `rolling_vitals(df, windows=(6, 12)) -> DataFrame`, with 80 columns named like `HR__mean6h` and `HR__slope12h`, float32.

- [x] **Step 1: Write the failing tests:**
  - `test_rolling_vitals_no_leak` (harness from Task 2).
  - `test_rolling_mean_min_max_over_observed_values`: HR [80, NaN, 100] gives mean6h 90, min6h 80, max6h 100 at row 3.
  - `test_slope_matches_hand_value`: HR [80, 90, 100] at ICULOS 1..3 gives slope6h 10.0. With [80, NaN, 100], the slope is still 10.0 (observed points only).
  - `test_std_and_slope_nan_with_one_observation`.
  - `test_window_drops_old_values`: HR = 200 at row 1, then 80 for rows 2..8, gives max6h 80 at row 8.
  - `test_unmeasured_variable_gives_all_nan_without_warning`: EtCO2 is all NaN, so all its rolling columns are NaN. Run with `pytest.warns` disallowed, i.e. `warnings.simplefilter("error")`.
- [x] **Step 2:** Run the tests. Expected: fail.
- [x] **Step 3:** Implement with grouped `rolling(w, min_periods=1)` for mean, min and max, `min_periods=2` for std, and the rolling-sum slope formula from the feature-set section. Compute in float64 and cast to float32 at the end. *Done; std also requires 2 observations via the same count mask. Extra tests pin sample std (ddof=1), the column order and patient boundaries. Real data: 80 columns in 42.5 s, no warnings, no inf.*
- [x] **Step 4:** Run `.venv/bin/python -m pytest -q`. Expected: all pass.

### Task 4: Static features, scores, assembly and feature selection

**Files:**
- Modify: `src/features.py`, `tests/test_features.py`, `tests/test_no_leakage.py`

**Interfaces:**
- Produces:
  - `static_features(df) -> DataFrame` (6 columns)
  - `clinical_scores(last: DataFrame) -> DataFrame` (3 columns)
  - `build_features(df) -> DataFrame`: identifier and label columns `patient_id, hospital, hour, ICULOS, SepsisLabel, septic_patient, onset_iculos, positive_at_entry`, then the 191 feature columns
  - `feature_group(col: str) -> str`, returning one of `last, measurement, rolling, static, score, time`
  - `select_features(columns, drop_groups=("time",), variables: list[str] | None = None) -> list[str]`. `variables` restricts to features derived from those source variables plus `static`; Phase 4 uses it for the vitals-only ablation.

- [x] **Step 1: Write the failing tests:**
  - `test_build_features_no_leak` (harness, on the full builder).
  - `test_unit_flags`: (Unit1, Unit2) = (1, 0) gives micu 1; (0, 1) gives sicu 1; (NaN, NaN) gives unknown 1.
  - `test_unit_unknown_is_in_measurement_group`: `feature_group("unit__unknown") == "measurement"` and `feature_group("unit__micu") == "static"`.
  - `test_sirs_counts_met_criteria`: Temp 38.5, HR 95, Resp 18, WBC NaN gives 2.
  - `test_qsofa_partial`: Resp 22, SBP 100 gives 2.
  - `test_shock_index_nan_when_sbp_zero_or_missing`.
  - `test_default_selection_excludes_iculos_and_whole_stay_columns`: the result of `select_features(df.columns)` does not contain `ICULOS`, `septic_patient`, `onset_iculos` or `positive_at_entry`, and has length 191.
  - `test_select_vitals_only`: every selected column's source is in `config.VITALS`, or the column is static.
  - `test_drop_measurement_group`: no column ends in `__hours_since` or `__count24h`.
- [x] **Step 2:** Run the tests. Expected: fail.
- [x] **Step 3:** Implement. `build_features` calls `clean` itself, so callers pass the raw hourly frame. *Done. `build_features(df, skip=())` passes `skip` to `clean` (Calcium sensitivity analysis, 0008) and sorts by patient and hour. Extra tests: SIRS/qSOFA thresholds, sorting, Calcium skip, unknown columns raise in `feature_group`/`select_features`. `select_features(variables=...)` does not restrict `static` or `time`. Added helper `feature_sources(col)`. 2,000-patient real sample: 191 features, no inf.*
- [x] **Step 4:** Run `.venv/bin/python -m pytest -q`. Expected: all pass.

### Task 5: Build script and leakage check on real data

**Files:**
- Modify: `src/features.py` (add `main()` for `python -m src.features`)
- Modify: `tests/test_no_leakage.py`

**Interfaces:**
- Produces: `data/processed/features.parquet`, `results/tables/cleaning_report.csv`.

- [x] **Step 1: Write the failing test** `test_real_data_no_leak_sample`, skipped if `hourly.parquet` is missing. It takes 30 random patients (seed 2027; at least 10 septic and 5 from each hospital) and runs the harness at 3 random cut points per patient.
- [x] **Step 2: Prove the test can fail.** It passes at first, because `build_features` exists from Task 4. Temporarily switch `last_values` from `ffill` to `bfill` and run the test: it must FAIL. Then revert and confirm it passes again.
- [x] **Step 3:** Implement `main()`. Build per hospital to limit memory, concatenate, write the parquet, and print the build time, the shape, and the NaN fraction per feature group.
- [x] **Step 4:** Run `.venv/bin/python -m src.features`. Expected: 1,552,210 rows; 199 columns = 8 identifier/label columns (including ICULOS, the excluded `time` feature) + 191 features; it finishes without running out of memory on 16 GB. Record the real build time and file size in the devlog. *Done: 48 s, 196 MB, peak footprint 5.3 GB. `main()` uses a tested `build_all(df)` (per-hospital build) and also writes the cleaning report; `FEATURES_PARQUET` added to config.*
- [x] **Step 5:** Run `.venv/bin/python -m pytest -q`. Expected: all pass.

### Task 6: Patient-level splits

**Files:**
- Create: `src/splits.py`
- Create: `tests/test_splits.py`

**Interfaces:**
- Consumes: `eda.patient_table(df)`.
- Produces:
  - `make_splits(patients: DataFrame, test_size=0.2, n_folds=5, seed=config.SEED) -> DataFrame`, with columns `patient_id, hospital, septic_patient, split ("train"|"test"), fold (0..4 for train, -1 for test)`
  - `main()` writes `data/processed/splits.parquet` and `results/tables/split_summary.csv` (patients and septic % per hospital × split × fold)

- [x] **Step 1: Write the failing tests** (synthetic patient table: 2 hospitals × 500 patients, 8% septic):
  - `test_no_patient_in_two_splits`.
  - `test_test_fraction_is_20_percent_per_hospital`: within ±1 patient.
  - `test_stratified_septic_rate`: the test-set septic % is within 1 percentage point of the hospital's.
  - `test_folds_partition_train_patients`: the folds are disjoint, their union is the training set, and each fold has 20% ± 1 patient of it.
  - `test_splits_are_per_hospital`: no fold or split mixes in counts from the other hospital, and each hospital's patients are split independently.
  - `test_deterministic_with_seed`: two calls are equal.
  - `test_real_split_counts` (skipped without data): test sizes 4,067–4,068 (A) and 4,000 (B).
- [x] **Step 2:** Run `.venv/bin/python -m pytest tests/test_splits.py -q`. Expected: fails with ImportError.
- [x] **Step 3:** Implement per hospital: `train_test_split(stratify=septic_patient, random_state=seed)`, then `StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)` on the training patients, with y = `septic_patient` and groups = `patient_id`.
- [x] **Step 4:** Run `.venv/bin/python -m src.splits`, then `.venv/bin/python -m pytest -q`. Expected: all pass, and the split summary is written. *Done: test A 4,068 (8.80% septic) / B 4,000 (5.70%); folds A 3,253–3,254, B 3,200, septic % within 0.03 pp of the hospital rate. Extra tests: output dtypes, folds stratified, `split_summary`, `main`. `test_stratified_septic_rate` now also checks 10 seeds, because a mutation check showed one seed could pass without stratification. `SPLITS_PARQUET` added to config.*

### Task 7: Shortcut diagnostic and docs

**Files:**
- Modify: `src/eda.py`, `tests/test_eda.py`, `notebooks/01_eda.ipynb` (one new section)
- Modify: `docs/data.md` (feature and split contracts), `docs/roadmap.md`, `docs/devlog/<date>.md`

**Interfaces:**
- Produces: `label_rate_by_iculos(df, edges=(0, 12, 24, 36, 48, 60, 72, 120, 400)) -> DataFrame`, with columns `hospital, iculos_bin, rows, positive_rows, positive_pct`. The notebook writes `results/tables/label_rate_by_iculos.csv`, like the Phase 1 EDA tables (*changed after the Phase 2 code review; the function only returns the table*).

- [x] **Step 1: Write the failing test** `test_label_rate_by_iculos`, on the toy frame from `test_eda.py`, with hand-computed rates.
- [x] **Step 2:** Run it. Expected: fails with ImportError.
- [x] **Step 3:** Implement it, add the notebook section, and re-execute the notebook (`jupyter nbconvert --execute --inplace`). Expected: no error outputs.
- [x] **Step 4:** Update `docs/data.md` with the feature naming and groups and the `splits.parquet` contract, and tick Phase 2 in the roadmap.
- [x] **Step 5:** Run `.venv/bin/python -m pytest -q`, then run `/code-review` on the Phase 2 diff (per CLAUDE.md). Fix any confirmed findings and re-run the tests. *Done: 4 nits, all fixed (see devlog session 3); decision 0012 added. Bins switched to (lo, hi] to match decision 0006.*
- [x] **Step 6:** Commit locally as `Phase 2 Task 7: <summary>` (Tony pushes manually).

**Phase 2 is done when:** all tests pass (including the leakage harness on real patients), `features.parquet` and `splits.parquet` exist, and decisions 0006–0010 are linked from the devlog.
