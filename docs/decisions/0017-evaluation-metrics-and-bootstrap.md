---
title: 0017 — Evaluation metrics, utility validation, bootstrap and the pre-specified H1 criterion
type: decision
id: 0017
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, evaluation, metrics, bootstrap, hypotheses]
---

# 0017 — Evaluation metrics, utility validation, bootstrap and the pre-specified H1 criterion

## Context
[[evaluation]] lists the metrics but left several definitions open (alert burden, lead time, calibration fits), how the utility score is verified, how CIs are built for differences, which metric decides RQ1, and what result would count as support for H1. All of these are fixed here, before any model result exists.

## Options considered
- **Utility check:** re-derive from the paper (error-prone) vs **test against the official scoring code (chosen)**.
- **Bootstrap unit:** rows (wrong: rows of a patient are dependent) vs **patients (chosen)**; stratified vs **simple resampling (chosen, simpler and standard)**.
- **H1:** judge after seeing results vs **pre-specified rule (chosen)**.

## Decision
Approved by Tony, 2026-12-15 (plan revision 3).

**Utility score.** Constants dt_early = −12, dt_optimal = −6, dt_late = 3, max_u_tp = 1, min_u_fn = −2, u_fp = −0.05, u_tn = 0, with time measured as `ICULOS − onset_iculos` ([[decisions/0004-onset-on-iculos-scale]]). `src/utility.py` is tested against the official `evaluate_sepsis_score.py` (github.com/physionetchallenges/evaluation-2019, commit `467c49b514542be7a4a0bafe40fa2c3b064dda2e`, BSD-2-Clause), vendored with its license in `tests/reference/`: per patient and normalised, on synthetic patients (including late-starting and first-row-positive records) and on 30 real patients. `normalized_utility` returns **NaN when its denominator is 0** (a cohort without septic patients).

**Metrics** (row level unless stated):
- Discrimination: AUROC; AUPRC with prevalence reported next to it.
- Calibration (probability models only): Brier; calibration-in-the-large intercept *a* from logit P(y) = *a* + logit(p) with the offset fixed; calibration slope *b* from logit P(y) = *a* + *b*·logit(p); distances from ideal |*a*| and |*b* − 1|. Weighted Newton–Raphson, p clipped to [1e-6, 1 − 1e-6]; checked against statsmodels.
- Reliability table: 10 quantile bins.
- Alerts at the frozen threshold:
  - `patient_sensitivity`: septic patients with ≥ 1 alert at `ICULOS − onset ∈ [−12, 3]`;
  - `median_lead_h`: onset − ICULOS of the first such alert, over detected septic patients;
  - `alerts_per_100_pd`: alert episodes (0→1 transitions, including an alert in the first row) per 100 patient-days, patient-days = rows / 24;
  - `false_alarm_patient_pct`: non-septic patients with ≥ 1 alert;
  - `alert_precision`: P(SepsisLabel = 1 | alert), row level.
- Rule baselines get no calibration metrics.

**Uncertainty.** 95% percentile CIs from a simple patient-level bootstrap (resample patients with replacement; all rows of a patient share the patient's multiplicity as a weight). B = 1,000 for the final run, 50 for the development run. The same patient draws are reused for every model on a given test set, so differences between models on the same patients are **paired**. Differences across test sets (same-model drop) use **independent** draws per test set. Replicates where a metric is undefined (e.g. no septic patient) give NaN; CIs use the valid replicates, and `n_valid` is reported.

**Primary metric.** **AUROC is the primary metric for both RQ1 contrasts** ([[decisions/0013-external-test-set-and-rq1-contrasts]]); all other metrics are secondary.

**H1 criterion** (evaluated on the primary cohort, `test20`, for each direction separately). **LightGBM is the primary model for the verdict; LR is secondary; rule baselines are not applicable** (they have no calibration). For the imported model in direction A→B (local model: the same model type trained on B, B→B on B-test), and likewise for B→A, **H1 is supported** if all of the following hold:
- (a) the imported model's calibration intercept CI excludes 0, **or** its calibration slope CI excludes 1;
- (b) on a measure that meets (a), the imported model's point estimate is further from ideal than the local model's on the same patients. Distance from ideal is |intercept| or |slope − 1|. The paired-bootstrap CI of the distance difference is reported alongside;
- (c) the imported-vs-local AUROC loss (local − imported, point estimate) is < 0.05.

The result per direction is "supported" or "not supported", with each of (a), (b) and (c) shown. S1 and S2 verdicts ([[decisions/0016-early-septic-sensitivity-cohorts]]) are reported as sensitivity only. Output: `results/tables/h1_verdict.csv` with columns `model, primary_model, direction, cohort, criterion_a, a_measure, criterion_b, criterion_c, auroc_loss, supported`.

## Reasoning
- The official code is the definition of the utility score; matching it to 1e-9 removes any doubt about our implementation, including the row-index vs ICULOS question of 0004.
- Rows within a patient are strongly correlated, so only patient-level resampling gives honest CIs (AGENTS constraint 6). Weights make the bootstrap fast and are tested to equal physical duplication.
- Pre-specifying the primary metric and the H1 rule prevents choosing, after the fact, whichever measure tells the best story. H1 says "AUROC drops modestly but calibration degrades substantially"; (a)–(c) translate "substantially" and "modestly" into checkable conditions, and (b) makes sure the calibration problem is caused by the move, not already present in the local model.

## Consequences
- `src/utility.py`, `src/evaluate.py`, `src/bootstrap.py`, `src/final_eval.py` (`h1_verdict`).
- [[evaluation]] and [[project-brief]] §4–5 updated to point here.

## Links
[[evaluation]] · [[project-brief]] · [[decisions/0004-onset-on-iculos-scale]] · [[decisions/0013-external-test-set-and-rq1-contrasts]] · [[decisions/0016-early-septic-sensitivity-cohorts]] · [[superpowers/plans/2026-12-15-phase3-models-evaluation]]
