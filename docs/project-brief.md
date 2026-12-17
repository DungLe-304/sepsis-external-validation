---
title: Project Brief
type: brief
tags: [project, sepsis]
updated: 2026-12-17
---

# Project Brief — Does a Sepsis Early-Warning Model Survive a Change of Hospital?

## 1. Clinical background
**Sepsis** is a life-threatening organ dysfunction caused by a dysregulated host response to infection (Sepsis-3 definition, Singer et al., 2016). It is one of the leading causes of death in intensive care units. Each hour of delay in antibiotic treatment is associated with higher mortality, so hospitals want automated systems that watch patients' vital signs and lab results and raise an alarm *before* clinicians would otherwise recognise sepsis.

## 2. The machine learning task
- **Input:** an hourly time series per ICU patient: 8 vital signs, 26 lab values, 6 demographic/administrative variables.
- **Output:** at **every hour** *t*, a risk score / binary prediction: "is this patient about to become septic?"
- **Constraint:** at hour *t* the model may only use data from hours ≤ *t* (real-time setting).
- **Nature:** binary classification on irregular, heavily missing multivariate time series with severe class imbalance (~2% positive rows).

## 3. Why external validation is the interesting question
Most published sepsis models report performance on data from the same hospital they were trained on. In deployment, models meet different patient populations, different lab-ordering habits, different measurement frequencies and different documentation practices.

The best-known cautionary tale is the **Epic Sepsis Model**, deployed in hundreds of US hospitals. An independent external validation at Michigan Medicine (Wong et al., JAMA Internal Medicine, 2021) found much lower discrimination than the vendor reported, many missed sepsis cases and a large number of alerts. The PhysioNet 2019 Challenge itself scored algorithms on a hidden third hospital, and generalisation to it was a central concern (Reyna et al., 2020).

This project asks a focused, answerable version of that question with open data.

## 4. Research questions
- **RQ1 (degradation):** How much do discrimination (AUROC, AUPRC), the challenge utility score and calibration drop when a model trained on Hospital A is evaluated on Hospital B (and vice versa)? Two contrasts are reported, each with a 95% patient-bootstrap CI ([[decisions/0013-external-test-set-and-rq1-contrasts]]):
  - **Primary — imported vs local:** the imported model vs the locally trained model on the *same* test patients (A→B vs B→B on B's test set; B→A vs A→A on A's test set), with a paired bootstrap. This isolates where the model was trained.
  - **Secondary — same-model drop:** one model's internal vs external performance (A→A vs A→B; B→B vs B→A), with an unpaired bootstrap. This mixes the move with how hard each test set is.
  - **AUROC is the primary metric for both contrasts**; the other metrics are secondary ([[decisions/0017-evaluation-metrics-and-bootstrap]]).
- **RQ2 (mechanism):** Which features drive the gap? In particular, does the model rely on *measurement patterns* (whether/when a lab was ordered — hospital practice) rather than *physiology* (the measured values)?
- **RQ3 (mitigation):** Which inexpensive fixes recover performance? Arms, label budgets and protocol: [[decisions/0018-phase4-fix-arms]], [[decisions/0019-target-label-budgets]], [[decisions/0020-phase4-evaluation-protocol]] (all designed after the Phase 3 test results).
  1. A new threshold, or recalibration (intercept-only; intercept + slope), on a small labelled sample from the target hospital. Isotonic recalibration was dropped on 2026-12-16 (overfits at small n; ties can shift AUROC).
  2. Training on pooled A+B data (and evaluating with leave-hospital-out logic where possible).
  3. Removing missingness indicators / measurement-frequency features.
  4. (Optional) Restricting to vital signs only, which are measured more uniformly across hospitals.

## 5. Hypotheses (to be tested, not assumed)
- H1: AUROC drops modestly across hospitals, but **calibration degrades substantially** (predicted risks no longer match observed rates). The pre-specified rule for when H1 counts as supported (per direction; LightGBM primary, LR secondary) is in [[decisions/0017-evaluation-metrics-and-bootstrap]].
- H2: Missingness/measurement-frequency features are among the most important features internally and contribute disproportionately to the external gap. Pre-specified rule (decided on the 80% splits): [[decisions/0021-phase4-primary-measures-h2-h3]].
- H3: Recalibration on a small target sample (n = 1,000) restores calibration; pooled training improves AUROC without worsening Brier. Pre-specified rule, with separate verdicts for each half: [[decisions/0021-phase4-primary-measures-h2-h3]].
  - *Original H3 (2026-12-15), superseded 2026-12-16:* "Recalibration on a small target sample restores calibration but not discrimination; pooled training improves both." Reason: monotone recalibration cannot change AUROC, so "but not discrimination" is guaranteed by the math, not a testable claim. Only the calibration half was kept.

## 6. Study design
### 6.1 Data
PhysioNet/CinC Challenge 2019 public training data: Hospital A (training_setA, 20,336 patients) and Hospital B (training_setB, 20,000 patients). Details in [[data]].

### 6.2 Validation matrix
| Train ↓ / Test → | Hospital A | Hospital B |
|---|---|---|
| **A** | Internal (A→A, patient-level held-out split) | **External (A→B)** |
| **B** | **External (B→A)** | Internal (B→B, patient-level held-out split) |

- Within each hospital: hold out a patient-level test split (e.g. 20%, stratified by whether the patient ever develops sepsis). Tune hyperparameters with StratifiedGroupKFold (5 folds) on the remaining 80% only — [[decisions/0010-patient-splits]].
- External evaluation uses the other hospital's held-out 20% (the same patients as that hospital's internal test) as primary, and the whole other hospital as a secondary table for the external cells only — [[decisions/0013-external-test-set-and-rq1-contrasts]]. Tuning, early stopping and thresholds use only the training hospital's 80% — [[decisions/0015-tuning-threshold-freeze-protocol]].

### 6.3 Models (simple → complex)
1. **Clinical rule baseline:** qSOFA-like / SIRS-like score computable from available variables (no ML).
2. **Logistic regression** (with imputation + scaling + missingness indicators, all fitted inside the training pipeline — [[decisions/0012-missingness-encoding]]).
3. **Gradient boosting** (LightGBM) — main model — [[decisions/0014-phase3-models]].
4. *(Optional)* GRU/LSTM over the hourly sequence.

### 6.4 Features (past-only)
- Last observed value (forward-fill within patient) for each variable.
- Missingness encoded per variable by "hours since last measurement" (NaN until first observed) and the 24 h measurement count; binary indicator columns are not stored but added by the logistic-regression pipeline — [[decisions/0012-missingness-encoding]].
- Rolling statistics over the last 6 and 12 hours (mean, min, max, std, slope) for vital signs.
- Count of measurements in the last 24 h (measurement intensity).
- HospAdmTime, Age (capped at 89), Gender, ICU unit flags (MICU / SICU / unknown).
- **ICULOS is excluded from the default feature set** (record-length shortcut) and tested as a Phase 4 ablation — [[decisions/0006-exclude-iculos-time-features]].
- Simple clinical scores (e.g., SIRS criteria count, shock index = HR/SBP).

### 6.5 Evaluation
See [[evaluation]]: AUROC, AUPRC, normalized utility score, calibration (slope, intercept, plot, Brier), alert burden at fixed thresholds, patient-level metrics, 95% bootstrap CIs over patients.

### 6.6 Analysis
- **Dataset shift description:** compare prevalence, length of stay, missingness rates and distributions of key variables between A and B (standardized mean differences).
- **SHAP** importance per model; compare top features trained on A vs B.
- **Ablations** as in RQ3.

## 7. Scope
**In scope:** PhysioNet 2019 hospitals A and B; hourly early-warning models (clinical baseline, logistic regression, gradient boosting; optional GRU/LSTM); internal vs external validation; calibration, alert burden, SHAP, ablations and recalibration.

**Non-goals:**
- A deployable or clinically validated tool.
- Chasing the challenge leaderboard or state-of-the-art scores.
- Credentialed datasets (e.g. MIMIC) or the hidden hospital C.
- Imaging or clinical-text models.

## 8. Deadlines
- Purpose: an **independent project** ([[decisions/0024-phase5-scope]]).
- No fixed completion date. Quality over speed.
- Phase timing: see [[roadmap]].

## 9. Expected deliverables
1. Clean, reproducible repository with tests.
2. README written as a project summary that a professor can read in 3 minutes: main result, figure, key numbers with CIs, limitations, how to run it.
3. One main figure: AUROC of the imported, pooled and local models at each hospital. The other figures stay in `results/`.
4. Project page (`site/`, for GitHub Pages) and a 1-page PDF summary printed from it (`reports/summary.pdf`).

*Until 2026-12-17 the plan was a 4–6 page report with 3–5 figures; see [[decisions/0024-phase5-scope]].*

## 10. Limitations to acknowledge
- Only two hospitals, both in the US; the third (hidden) hospital is not available.
- Sepsis-3 labels are derived algorithmically from EHR data, not clinician adjudication — label noise.
- Retrospective evaluation only; no prospective or clinical-workflow evaluation.
- Hospital identity is confounded with time period, population and documentation practice — we can describe the gap but not fully attribute it.
- Not a medical device; not for clinical use.

## 11. Skills this project demonstrates
Research: framing a question, experimental design, leakage awareness, external validity, calibration, uncertainty quantification, honest limitations.
Industry: messy real-world data, imbalanced classification, gradient boosting, SHAP, reproducible pipelines, communicating clinical/operational impact (alert burden).

## Related notes
[[roadmap]] · [[data]] · [[evaluation]] · [[references]] · [[handoff]] · [[ideas]]
