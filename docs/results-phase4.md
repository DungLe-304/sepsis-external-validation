---
title: Phase 4 results
type: results
phase: 4
tags: [results, phase4, rq2, rq3, h2, h3]
updated: 2026-12-17
---

# Phase 4 results — which fixes recover the external loss?

> **Everything here is post-Phase 3:** the analyses were designed after the Phase 3 test results were seen ([[decisions/0018-phase4-fix-arms]]).
> Each table is labelled **test20** (pre-specified, scored once) or **explore80** (80% training splits, exploratory).
> This is an independent project, not a diagnostic tool.

**How to read the numbers**
- **Gain** = arm − imported model, on the same target patients. Higher is better for AUROC and utility; **lower is better for Brier and log-loss**.
- **A→B** means hospital A's model used on hospital B's patients. Models are LightGBM unless marked LR.
- **test20 intervals** are 95% patient-bootstrap CIs (B = 1,000), **not adjusted for multiplicity**.
- **Target labels** are the labelled patients the fix needs from the new hospital. On test20, "all" is its whole 80% split (about 16,000 patients).

Full table: `results/phase4/tables/rq3_results.csv`, built by `python -m src.phase4_report` from the committed tables.

## 1. Short answer to RQ3
- **Pooled training recovers most of the AUROC loss** in both directions, but it **needs all target labels**. It is not a low-label fix, and it does not beat a model trained locally on those same labels.
- **A new threshold from 1,000 labelled patients does not improve utility** in either direction. This is a null result: it trades missed cases against false alarms.
- **Recalibration from 1,000 labelled patients improves calibration for B→A, not for A→B**, where there was little miscalibration to fix.
- **The no-label fixes make things worse.** Removing missingness features or keeping only vital signs lowers AUROC in both directions.

## 2. RQ3 results (test20, post-Phase 3)

**Headline comparisons**

| ID | Arm | Target labels | Metric | A→B | B→A |
|---|---|---|---|---|---|
| H-1 | `pooled` | all | AUROC | +0.088 [0.070, 0.110] | +0.069 [0.056, 0.083] |
| H-2 | `threshold` | 1,000 | Utility | −0.006 [−0.019, 0.006] | +0.002 [−0.012, 0.017] |

- **H-1:** `pooled` improves AUROC in both directions.
- **H-2 is a null result.** Both CIs cover 0.

**Secondary pre-specified comparisons, LightGBM**

| ID | Arm | Target labels | Metric | A→B | B→A |
|---|---|---|---|---|---|
| S-1 | `no_missing` | none | AUROC | −0.077 [−0.104, −0.051] | −0.051 [−0.069, −0.034] |
| S-2 | `vitals_only` | none | AUROC | −0.108 [−0.137, −0.080] | −0.084 [−0.104, −0.063] |
| S-3 | `threshold` | all | Utility | +0.000 [−0.014, 0.015] | +0.008 [−0.008, 0.024] |
| S-4 | `recal_int` | all | Brier | +0.00001 [−0.00000, 0.00003] | −0.00024 [−0.00031, −0.00017] |
| S-4L | `recal_int` | all | Log-loss | −0.00006 [−0.00021, 0.00009] | −0.00061 [−0.00106, −0.00009] |
| S-5 | `recal_int` | 1,000 | Brier | +0.00003 [0.00001, 0.00006] | −0.00024 [−0.00030, −0.00017] |
| S-5L | `recal_int` | 1,000 | Log-loss | +0.00015 [0.00001, 0.00030] | −0.00055 [−0.00100, −0.00003] |
| S-6 | `recal_int_slope` | all | Brier | −0.00003 [−0.00007, −0.00000] | −0.00043 [−0.00057, −0.00029] |
| S-6L | `recal_int_slope` | all | Log-loss | −0.00023 [−0.00049, 0.00001] | −0.00159 [−0.00222, −0.00089] |
| S-7 | `recal_int_slope` | 1,000 | Brier | +0.00004 [0.00003, 0.00006] | −0.00042 [−0.00055, −0.00028] |
| S-7L | `recal_int_slope` | 1,000 | Log-loss | +0.00018 [−0.00003, 0.00037] | −0.00147 [−0.00209, −0.00080] |

**Secondary pre-specified comparisons, logistic regression**

| ID | Arm | Target labels | Metric | A→B | B→A |
|---|---|---|---|---|---|
| LR-threshold-1000 | `threshold` | 1,000 | Utility | −0.007 [−0.020, 0.009] | +0.003 [−0.004, 0.011] |
| LR-threshold-all | `threshold` | all | Utility | −0.001 [−0.019, 0.017] | +0.008 [−0.004, 0.019] |
| LR-recal_int-1000 | `recal_int` | 1,000 | Brier | +0.00002 [0.00001, 0.00002] | −0.00056 [−0.00075, −0.00039] |
| LR-recal_int_slope-1000 | `recal_int_slope` | 1,000 | Brier | −0.00007 [−0.00024, 0.00003] | −0.00135 [−0.00192, −0.00082] |
| LR-pooled-all | `pooled` | all | AUROC | +0.078 [0.060, 0.099] | +0.086 [0.069, 0.104] |

- At n = 1,000, each value is the mean over 50 random draws. The CI covers test-patient sampling only, not the variation between draws.
- `no_missing` uses imputation seed 2027. Over 5 seeds its gain ranges from −0.077 to −0.058 (A→B) and from −0.059 to −0.051 (B→A).

### 2.1 Why the new threshold gains nothing (test20, post-Phase 3)
The new threshold moves errors from one side to the other.

| | A→B | B→A |
|---|---|---|
| Patient sensitivity, imported model | 0.583 | 0.891 |
| Non-septic patients alerted, imported model | 25.0% | 71.4% |
| **Change with `threshold`, n = 1,000** | | |
| Patient sensitivity | +0.048 [0.030, 0.068] | −0.057 [−0.076, −0.039] |
| Non-septic patients alerted (points) | +6.1 [5.6, 6.7] | −8.6 [−9.2, −8.0] |
| Alert episodes per 100 patient-days | +9.1 [8.1, 10.1] | −10.9 [−12.5, −9.3] |
| Utility (H-2) | −0.006 [−0.019, 0.006] | +0.002 [−0.012, 0.017] |

- **A→B:** more septic patients are caught, but more non-septic patients trigger alerts.
- **B→A:** there are fewer false alarms, but more septic patients are missed.
- A threshold cannot change how patients are ranked, so the AUROC loss stays as it was.

### 2.2 Pooled vs local (test20, post-Phase 3)

| Model | Metric | A→B | B→A |
|---|---|---|---|
| LightGBM | AUROC | −0.008 [−0.015, −0.001] | −0.006 [−0.013, 0.000] |
| LightGBM | Utility | −0.009 [−0.036, 0.018] | −0.006 [−0.024, 0.012] |
| LR | AUROC | −0.009 [−0.019, 0.001] | −0.005 [−0.011, 0.001] |
| LR | Utility | −0.016 [−0.038, 0.006] | +0.001 [−0.017, 0.022] |

- **For A→B, `pooled` is slightly below the local model:** AUROC −0.008 [−0.015, −0.001]. The two are not equal.
- **For B→A,** the estimate is also below 0, and its CI just reaches 0: −0.006 [−0.013, 0.000].
- **Share of the gap recovered:** about 92% of the local − imported AUROC gap in each direction (ratio of point estimates, no CI).
- **In practice:** a hospital with all of its labels could train its own model and do at least as well on AUROC.

## 3. How many target labels are needed? (explore80, post-Phase 3, exploratory)
These results come from the 80% splits only. **None of the `pooled_n` or `local_n` results was tested on test20.**

![Label-budget curves, explore80](../results/phase4/figures/p4_budget_curves.png)
*Shaded bands show the spread across draws, not a confidence interval.*

Median gain [spread across draws, **not a CI**]. The spread is the 2.5–97.5 percentile range of 50 draws for the label fixes, the min–max of 10 draws for `pooled_n` and `local_n`, and the min–max of 5 folds for every arm at "all" (about 12,800 patients here).

| Arm | Target labels | Metric | A→B | B→A |
|---|---|---|---|---|
| `pooled_n` | 250 | AUROC | +0.011 [−0.006, 0.024] | +0.005 [−0.005, 0.013] |
| `pooled_n` | 1,000 | AUROC | +0.032 [0.025, 0.044] | +0.025 [0.005, 0.034] |
| `pooled_n` | 4,000 | AUROC | +0.057 [0.050, 0.070] | +0.044 [0.036, 0.050] |
| `pooled_n` | all | AUROC | +0.076 [0.069, 0.091] | +0.057 [0.056, 0.061] |
| `local_n` | 250 | AUROC | −0.073 [−0.141, 0.000] | −0.049 [−0.100, −0.011] |
| `local_n` | 1,000 | AUROC | +0.000 [−0.021, 0.014] | −0.002 [−0.014, 0.021] |
| `local_n` | 4,000 | AUROC | +0.056 [0.041, 0.071] | +0.045 [0.033, 0.054] |
| `local_n` | all | AUROC | +0.075 [0.074, 0.090] | +0.063 [0.057, 0.065] |
| `threshold` | 250 | Utility | −0.008 [−0.134, 0.023] | −0.009 [−0.128, 0.015] |
| `threshold` | 1,000 | Utility | +0.001 [−0.029, 0.024] | +0.003 [−0.020, 0.017] |
| `threshold` | 4,000 | Utility | +0.005 [−0.006, 0.025] | +0.009 [−0.003, 0.023] |
| `threshold` | all | Utility | +0.007 [−0.002, 0.024] | +0.010 [0.002, 0.018] |
| `recal_int` | 250 | Brier | +0.00004 [−0.00005, 0.00035] | −0.00025 [−0.00039, 0.00016] |
| `recal_int` | 1,000 | Brier | +0.00002 [−0.00004, 0.00016] | −0.00022 [−0.00034, −0.00012] |
| `recal_int` | 4,000 | Brier | +0.00002 [−0.00001, 0.00008] | −0.00023 [−0.00032, −0.00019] |
| `recal_int` | all | Brier | +0.00003 [0.00001, 0.00003] | −0.00025 [−0.00028, −0.00022] |
| `recal_int_slope` | 250 | Brier | +0.00003 [−0.00013, 0.00227] | −0.00039 [−0.00049, −0.00022] |
| `recal_int_slope` | 1,000 | Brier | −0.00004 [−0.00013, 0.00055] | −0.00043 [−0.00049, −0.00034] |
| `recal_int_slope` | 4,000 | Brier | −0.00005 [−0.00013, 0.00000] | −0.00045 [−0.00049, −0.00035] |
| `recal_int_slope` | all | Brier | −0.00005 [−0.00010, −0.00004] | −0.00045 [−0.00048, −0.00036] |

- **`pooled_n` at n = 1,000 looks promising but is exploratory:** median AUROC gain +0.032 (A→B) and +0.025 (B→A), while `local_n` gains about nothing at the same budget. It would need a fresh test set to confirm.
- **By n = 4,000 the advantage of pooling is gone:** `pooled_n` and `local_n` are about 0.001 apart in both directions.
- **At n = 250 a new threshold hurts on average:** mean utility gain −0.023 (A→B) and −0.020 (B→A). The means are lower than the medians because some draws go badly wrong.
- **Both training arms are optimistic:** their hyperparameters were tuned on data that include the evaluation fold. `local_n` for A→B at n = 250 is also flattered, because 3 of 10 draws fell back to the imported model ([[decisions/0019-target-label-budgets]]).

## 4. Ablations, not fixes (explore80, post-Phase 3)
AUROC gain over the imported model, 95% patient-bootstrap CI (B = 200).

| Arm | Target labels | Metric | A→B | B→A |
|---|---|---|---|---|
| `iculos` | none | AUROC | +0.023 [0.017, 0.030] | +0.034 [0.030, 0.039] |
| `no_unit` | none | AUROC | −0.003 [−0.006, 0.000] | −0.011 [−0.015, −0.008] |

- **`iculos` is an ablation, not a fix.** Its gain is not a reason to add ICU time to the model. The records were cut in a way that ties stay length to the label, and both hospitals share that artefact ([[decisions/0006-exclude-iculos-time-features]]).
- **`no_unit`:** dropping the ICU-unit flags does not help in either direction.

## 5. H2 — do measurement patterns drive the gap? (explore80, post-Phase 3)
**Not supported in either direction** under the pre-specified rule ([[decisions/0021-phase4-primary-measures-h2-h3]]; `h2_verdict.csv`).

| | A→B (A model) | B→A (B model) |
|---|---|---|
| (i) Measurement features in the top 10 (needs ≥ 5) | 3 | 2 |
| Measurement share of mean \|SHAP\| (share of features: 37.2%) | 32.5% | 23.0% |
| **Verdict (i)** | **False** | **False** |
| (ii) Default gap − `no_missing` gap, AUROC (CI must be above 0) | −0.007 [−0.021, 0.006] | +0.025 [0.016, 0.036] |
| (ii) `no_missing` − default imported AUROC (must be ≥ 0) | −0.077 [−0.091, −0.065] | −0.049 [−0.058, −0.040] |
| **Verdict (ii)** | **False** | **False** |
| **Combined** | **False** | **False** |

**This does not show that missingness is irrelevant.**
- **The `no_missing` arm leaves missingness detectable.** After donor imputation, a small model can still tell which values were never observed: median AUROC 0.874 (A) and 0.871 (B) across variables. Part of this may be real physiology, because sicker patients get more tests ([[decisions/0022-missingness-and-ablation-arms]]).
- **SHAP understates missingness.** LightGBM's handling of a missing `__last` value is credited to the `__last` feature, not to the measurement group ([[decisions/0023-shap-explanation-design]]).
- So the arm tests a *reduced* missingness signal, not its absence.

## 6. H3 — recalibration and pooling (test20, post-Phase 3)
Pre-specified rule: [[decisions/0021-phase4-primary-measures-h2-h3]]; `h3_verdict.csv`.

| | A→B | B→A |
|---|---|---|
| Brier gain, `recal_int_slope`, n = 1,000 (CI must be below 0) | +0.00004 [0.00003, 0.00006] | −0.00042 [−0.00055, −0.00028] |
| Intercept, imported | 0.10 [−0.05, 0.24] | −0.24 [−0.33, −0.14] |
| Intercept, recalibrated (CI must cover 0) | 0.01 [−0.13, 0.14] | 0.01 [−0.08, 0.11] |
| Slope, imported | 0.87 [0.78, 0.98] | 0.74 [0.68, 0.81] |
| Slope, recalibrated (CI must cover 1) | 0.96 [0.85, 1.08] | 0.99 [0.90, 1.08] |
| **Verdict (i): recalibration restores calibration** | **False** | **True** |
| AUROC gain, `pooled` (CI must be above 0) | +0.088 [0.070, 0.110] | +0.069 [0.056, 0.083] |
| Brier gain, `pooled` (must be ≤ 0) | −0.00047 [−0.00068, −0.00024] | −0.00092 [−0.00115, −0.00068] |
| **Verdict (ii): pooling improves AUROC without worsening Brier** | **True** | **True** |
| **Combined** | **False** | **True** |

- **A→B fails (i) on Brier alone,** which gets very slightly worse. Decision 0021 stated in advance that (i) might fail here, because the imported model had little miscalibration to fix.
- **B→A passes (i) for the average of 50 draws.** One draw of 1,000 patients can land further away: the recalibrated slope ranges from 0.84 to 1.12 across draws (2.5–97.5 spread, not a CI).
- A CI that covers 0 (intercept) or 1 (slope) is **compatible with** good calibration, not proof of it.
- Recalibration cannot change AUROC, because it keeps the order of the risks.

## 7. RQ2 — what the models rely on (explore80, post-Phase 3)
Mean SHAP per patient in log-odds; above 0 pushes the predicted risk up. These contrasts are descriptive and are not part of the H2 rule.

- **A→B misses** (A model, B's septic patients, 12 h before to 3 h after onset; 346 missed, 568 detected). The **measurement features separate the two groups most**: −0.30 for missed patients and +0.42 for detected ones. The last observed values follow, at +0.03 and +0.35.
- **B→A over-alerts** (B model, A's non-septic patients; 10,766 alerted, 4,070 not). The **static features separate the two groups most**: +0.32 and −0.09. Nearly all of that is `HospAdmTime`, the time between hospital and ICU admission.
- **The two models rank features differently:** `FiO2__hours_since` is first for the A model, and `HospAdmTime` for the B model (`shap_top_features.png`, the union of each model's top 15, 24 features).
- SHAP describes what a model does, not what causes sepsis or the gap.

Figures: `shap_top_features.png`, `shap_a2b.png` and `shap_b2a.png` in `results/phase4/figures/`.

## 8. Limits to state in the report
- Phase 4 reuses the Phase 3 `test20` patients, and every analysis was designed after those results were known.
- The CIs are not adjusted for multiplicity.
- There are only two hospitals, so the results may not carry over to a third.
- `test20` is now spent for Phase 4. New ideas, including `pooled_n`, can only be explored on the 80% splits.

## Related notes
[[project-brief]] · [[evaluation]] · [[data]] · [[roadmap]] · [[devlog/2026-12-17]]
