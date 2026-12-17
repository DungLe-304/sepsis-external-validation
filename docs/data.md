---
title: Data
type: reference
tags: [data, physionet]
updated: 2026-12-17
---

# Data — PhysioNet/Computing in Cardiology Challenge 2019

**Source:** https://physionet.org/content/challenge-2019/1.0.0/
**License:** Creative Commons Attribution 4.0 (open access; cite Reyna et al., 2020 and the PhysioNet citation).

## Facts
- **Training set A:** 20,336 patients. **Training set B:** 20,000 patients. Total 40,336. Download ≈ 42 MB.
- Data come from ICUs of three hospital systems; two are public (A and B), the third was hidden and used only for challenge scoring. Per the challenge paper (Reyna et al., 2020), A = Beth Israel Deaconess Medical Center, B = Emory University Hospital. *(Checked against the paper, 2026-12-17.)*
- **Format:** one pipe-delimited `.psv` file per patient (e.g. `p000001.psv`), identical header, **one row per hour** in the ICU. Missing values are `NaN`.

## Variables (41 columns)
**Vital signs (8):** HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2

**Laboratory values (26):** BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN, Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium, Phosphate, Potassium, Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC, Fibrinogen, Platelets

**Demographics / admin (6):** Age, Gender, Unit1 (MICU), Unit2 (SICU), HospAdmTime (hours between hospital admission and ICU admission), ICULOS (ICU length of stay in hours, = the time index)

**Outcome (1):** SepsisLabel

> Confirm the exact column list from the header of a downloaded file; `src/config.py` should define the groups from the real header.

## Label definition (critical)
- Sepsis follows **Sepsis-3**: an acute change in SOFA score ≥ 2 together with clinical suspicion of infection (blood culture or IV antibiotic orders).
- Onset time *t_sepsis* = the earlier of *t_suspicion* and *t_SOFA*, given *t_SOFA* falls within 24 h before to 12 h after *t_suspicion*.
- **SepsisLabel = 1 for t ≥ t_sepsis − 6** for septic patients; 0 before. Non-septic patients are 0 throughout.
- ⇒ The label is **shifted 6 hours early**. Predicting `SepsisLabel` at hour *t* = predicting sepsis ~6 hours ahead.
- ⇒ For a septic patient, **t_sepsis = (first hour with SepsisLabel = 1) + 6**. Note that for patients who are septic on ICU arrival, the first positive hour can be hour 1 — consider how to handle them (keep, or report a sensitivity analysis excluding patients positive in the first few hours). Log the decision.

## Download
```bash
bash scripts/download_data.sh   # ~13 min; parallel curl from PhysioNet's S3 mirror + MD5 check
# slow fallback (8+ hours, no checksum check):
# wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P data/raw https://physionet.org/files/challenge-2019/1.0.0/training/
```
Result: `data/raw/training/training_setA/*.psv`, `data/raw/training/training_setB/*.psv` and `data/raw/manifest.tsv` (path, MD5). Why the mirror: [[decisions/0002-data-download-s3-mirror]].
Verified 2026-12-15: 20,336 A files, 20,000 B files, 0 MD5 mismatches; all 40,336 files share one identical 41-column header.

Official scoring code (utility score): https://github.com/physionetchallenges/evaluation-2019 — use it to validate our own implementation in `src/evaluate.py`.

## Known pitfalls
1. **Heavy missingness.** Vitals are recorded most hours; many labs are missing in >90% of rows. Missingness is informative (a clinician chose to order the test) — and is hospital-specific. This is central to RQ2.
2. **Row-level splitting leaks.** Always split by patient.
3. **Backward-fill / whole-stay statistics leak the future.** Only forward-fill and trailing windows.
4. **Class imbalance:** ~7% of patients and ~2% of rows are positive. Use AUPRC and utility, and a utility-optimal threshold; never report accuracy alone. **No class weights or `scale_pos_weight`:** they distort predicted probabilities, and calibration is a headline outcome — [[decisions/0014-phase3-models]].
5. **Patients with very short stays** or positive at admission behave differently — describe them in EDA.
6. **Units/ranges:** check implausible values (e.g., Temp, FiO2 scale 0–1 vs %); decide on clipping and log it.
7. **Hospital differences in units/practice** (e.g., EtCO2 or certain labs nearly absent in one hospital) — document in the shift analysis rather than "fixing" silently.

## Processed data contract (`data/processed/hourly.parquet`)
| column | type | note |
|---|---|---|
| patient_id | category | file stem, e.g. `p000001` |
| hospital | category | `A` or `B` |
| hour | int16 | 0-based row index within patient; **not** ICULOS − 1 (records can start late) |
| <34 measurements + 5 static> | float32 | as in source |
| ICULOS | int16 | hours since ICU admission; the time index *t* for leakage rules |
| SepsisLabel | int8 | as in source |
| septic_patient | bool | patient ever has SepsisLabel = 1 |
| onset_iculos | float32 | ICULOS of first positive row + 6; NaN for non-septic — [[decisions/0004-onset-on-iculos-scale]] |
| positive_at_entry | bool | SepsisLabel = 1 in the first recorded row — [[decisions/0005-patients-positive-at-entry]] |

`septic_patient`, `onset_iculos` and `positive_at_entry` use the whole stay: they are for EDA, stratification and evaluation only, **never model features**.
Built by `python -m src.load` (≈ 2.5 min); re-read ≈ 1 s; 1,552,210 rows; 17 MB on disk.

### Record structure (verified on all files, 2026-12-15)
- ICULOS increases by exactly 1 per row (no gaps); SepsisLabel never goes 1 → 0.
- Age, Gender, HospAdmTime are constant per patient; Unit1/Unit2 are either fully present or fully missing per patient (missing for 9,522 A / 6,095 B patients).
- Records often start after ICU admission (first ICULOS > 1): 7,497 patients in A (37%) vs 1,296 in B (6%).

## Feature table contract (`data/processed/features.parquet`)
Built by `python -m src.features` from the **raw** `hourly.parquet` (cleaning is applied inside; [[decisions/0007-cleaning-rules]], [[decisions/0008-calcium-unit-mix]]). 1,552,210 rows × 199 columns, sorted by patient and hour; built in 47 s, 196 MB on disk, peak memory footprint ≈ 5.0 GB (2026-12-15).

- **Identifier/label columns (8):** `patient_id, hospital, hour, ICULOS, SepsisLabel, septic_patient, onset_iculos, positive_at_entry`, with the dtypes of `hourly.parquet`. Never features, except `ICULOS` (group `time`).
- **Features (191, float32):** names are `<source>__<stat>` (double underscore, because sources such as `Bilirubin_direct` contain one). Every feature at hour *t* uses only that patient's rows with ICULOS ≤ *t* (`tests/test_no_leakage.py`, synthetic and 30 real patients).

| group | columns | count |
|---|---|---|
| `last` | `<var>__last`: last observed value, forward-filled within patient (34 vitals and labs) | 34 |
| `measurement` | `<var>__hours_since` (ICULOS − ICULOS of last observation, capped at 48, NaN before the first one); `<var>__count24h` (observations in the last 24 rows); `unit__unknown` — [[decisions/0009-icu-unit-encoding]] | 69 |
| `rolling` | 8 vitals × 6 h and 12 h × `mean, min, max, std, slope` over observed values, e.g. `HR__slope6h`; std (ddof = 1) and slope need ≥ 2 observations | 80 |
| `static` | `Age` (capped at 89), `Gender`, `HospAdmTime`, `unit__micu`, `unit__sicu` | 5 |
| `score` | `score__shock_index` (HR/SBP, NaN if SBP ≤ 0 or missing), `score__sirs` (0–4), `score__qsofa_partial` (0–2, no mentation) | 3 |
| `time` | `ICULOS` — **excluded by default** ([[decisions/0006-exclude-iculos-time-features]]) | 1 |

- There are no separate binary missingness indicators: missingness is encoded by `__hours_since` (NaN until first observed) and `__count24h`. NaNs are left for the Phase 3 model pipelines, which fit any imputation on training folds only — [[decisions/0012-missingness-encoding]].
- **Caveat for the Phase 4 missingness ablation:** dropping the `measurement` group does not remove the missingness signal, because the NaNs in `__last` and rolling columns still carry it for models that handle NaN natively (XGBoost, LightGBM). See [[decisions/0012-missingness-encoding]] and [[decisions/0009-icu-unit-encoding]].
  - **What Phase 4 did:** the `no_missing` arm also imputes the NaNs from donor rows ([[decisions/0022-missingness-and-ablation-arms]]). Missingness stays detectable afterwards: median AUROC 0.874 (A) and 0.871 (B) across variables (explore80, `p4_missingness_detectability.csv`). The arm reduces the signal; it does not remove it.
- Select model columns with `src.features.select_features(columns, drop_groups=("time",), variables=None)`; `feature_group(col)` gives a column's group and raises for non-feature columns.
- Sensitivity analysis with uncorrected Calcium: `build_features(df, skip=("Calcium",))` ([[decisions/0008-calcium-unit-mix]]).

## Splits contract (`data/processed/splits.parquet`)
Built by `python -m src.splits` — [[decisions/0010-patient-splits]]. One row per patient (40,336).

| column | type | note |
|---|---|---|
| patient_id | str | join key to `hourly.parquet` / `features.parquet` |
| hospital | str | `A` or `B`; each hospital is split on its own |
| septic_patient | bool | stratification variable |
| split | str | `train` (80%) or `test` (20%), stratified by `septic_patient`, seed 2027 |
| fold | int8 | 0–4 for `train` (StratifiedGroupKFold, groups = patient, seed 2027); −1 for `test` |

Test sets: A 4,068 patients (8.80% septic), B 4,000 (5.70%); folds: A 3,253–3,254, B 3,200 patients. Counts per hospital × split × fold: `results/tables/split_summary.csv`.

## Phase 3 artifacts contract
- `results/frozen/<model>_<hosp>.json` (committed): the frozen record of each model × training hospital: params, threshold (`null` + `never_alert: true` for never alert), n_iter, at_grid_edge, feature list, OOF metrics, `train_ids_sha256`, `n_train_patients`, git commit, sha256 of `features.parquet`, `splits.parquet` and the model file (`model_sha256`), creation time. No patient IDs. See [[decisions/0015-tuning-threshold-freeze-protocol]].
- `models/` (gitignored): `lgbm_<hosp>.txt` (LightGBM booster), `logreg_<hosp>.joblib` (scikit-learn pipeline). The rules need no file.
- `data/processed/predictions/` (gitignored, patient rows): `oof_<model>_<hosp>.parquet` (training-hospital OOF scores) and `test_<model>_<hosp>.parquet` (test scores), each with the ID columns, `split`, `score` (float32) and `alert` (bool, `score >= threshold`); test files add `test_set` (`test20` / `whole`). `src.final_eval.recompute_metrics` rebuilds every table from these files.
- Development-run outputs mirror this layout under `results/dev/`, `models/dev/` and `data/processed/predictions/dev/` (all gitignored).

## Phase 4 artifacts contract
All of it is post-Phase 3 ([[decisions/0020-phase4-evaluation-protocol]]). Every table has a `stage` column (`explore80` = 80% splits only, `test20` = the one-time test run) and `post_phase3 = True`. No committed file contains patient IDs. Results: [[results-phase4]].

- `results/phase4/phase3_manifest.json`: sha256 of every Phase 3 artifact. Check it with `python -m src.guards`.
- `results/phase4/frozen/` (committed):
  - `<model>_<arm>_<hosp>.json` and `<model>_pooled_AB.json`: frozen records of the retrained arms;
  - `label_fixes_<model>_<dir>.json`: the 50 draws at n = 1,000 plus n = all, with seeds and ID hashes, never IDs;
  - `test20_plan.json`: the 36 planned comparisons; `h2_gaps.json`: inputs to the H2 verdict;
  - `phase4_eval_run.json`: the test20 run log (one entry, `completed`).
- `results/phase4/tables/` (committed):

| stage | file | content |
|---|---|---|
| both | `rq3_results.csv` | every RQ3 result in one table, headline comparisons first |
| test20 | `p4_test20_comparisons.csv` | the 36 planned comparisons |
| test20 | `p4_test20_metrics.csv` | all metrics per arm vs imported, `pooled` vs local, internal AUROC |
| test20 | `p4_test20_levels.csv` | recalibrated and imported calibration intercept and slope |
| test20 | `h3_verdict.csv` | H3 verdicts (i), (ii) and combined |
| explore80 | `h2_verdict.csv` | H2 verdicts (i), (ii) and combined |
| explore80 | `p4_explore_arms.csv` | retrained arms vs imported and vs local |
| explore80 | `p4_explore_budget_draws.csv`, `p4_explore_budget_curves.csv` | gain per draw, and its summary per budget |
| explore80 | `p4_missingness_detectability.csv` | how well missingness can still be detected after imputation |
| explore80 | `p4_explore_calcium.csv`, `p4_cv_summary.csv` | Calcium sensitivity; cross-validation summary |
| explore80 | `p4_shap_top_features.csv`, `p4_shap_a2b.csv`, `p4_shap_b2a.csv` | SHAP ranking and the two contrasts |

- `results/phase4/figures/` (committed): `p4_budget_curves.png`, `shap_top_features.png`, `shap_a2b.png`, `shap_b2a.png` (all explore80).
- `python -m src.phase4_report` rebuilds `rq3_results.csv`, `p4_budget_curves.png` and `shap_top_features.png` from the committed tables, without patient data or models. It checks the committed Phase 3 files only, so it also runs on a fresh clone (until 2026-12-17 it needed the gitignored models and predictions and failed there).
- `python -m src.summary` writes `results/summary/summary_results.csv` (LightGBM on test20: imported, pooled, local, their differences and patient counts) and `results/summary/auroc_by_hospital.png`, the README figure. Committed tables only. The folder is separate because a new file in `results/tables/` would trip the Phase 3 check.
- Gitignored: `models/phase4/`, `data/processed/predictions/phase4/` and `results/phase4/dev/`.

## Related notes
[[project-brief]] · [[evaluation]] · [[results-phase4]] · [[roadmap]]
