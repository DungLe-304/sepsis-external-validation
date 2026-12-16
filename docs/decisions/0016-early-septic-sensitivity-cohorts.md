---
title: 0016 — Early-septic sensitivity cohorts S1 and S2
type: decision
id: 0016
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, labels, cohort, sensitivity]
---

# 0016 — Early-septic sensitivity cohorts S1 and S2

## Context
[[decisions/0005-patients-positive-at-entry]] kept all patients for the headline results and promised a sensitivity analysis without patients positive at entry, "and, if EDA warrants, without patients positive by ICULOS ≤ 6". The cut-off had to be fixed before any model result is seen.

SepsisLabel = 1 from onset − 6 h, so the first positive row is at onset − 6. The utility score rewards alerts from onset − 12 h (first positive row − 6) to onset + 3 h. A septic patient whose first positive row is one of the first 6 rows of the record has less than 6 hours of data before the label turns on, and part of the reward window lies before the record starts.

Counts from `hourly.parquet` and `splits.parquet` (2026-12-15), septic patients (in the test set):

| Definition | A | B |
|---|---|---|
| (a) positive at the first row (`positive_at_entry`) | 203 = 11.3% (36/358) | 223 = 19.5% (44/228) |
| (b) first positive **row index** < 6 | 406 = 22.7% (81/358) | 327 = 28.6% (67/228) |
| (c) first positive **ICULOS** ≤ 6 (0005's wording) | 380 | 326 |

Every patient in (c) is in (b). (b) adds 26 patients in A and 1 in B whose records start late in the ICU stay: ICU time overstates how much data the model saw for them.

## Options considered
1. Only (a): removes fewer patients, but keeps patients with 1–5 h of data before the label turns on.
2. (a) + (c): uses ICU time, which for A's late-starting records (37% of A) is not the amount of data the model saw.
3. **(a) + (b) as two pre-registered rows (chosen).**
4. Fix the definitions now but compute them in Phase 4.

## Decision
Approved by Tony, 2026-12-15:
- Headline results use **all** patients.
- **S1:** exclude septic patients with `positive_at_entry`.
- **S2:** exclude septic patients whose first positive row index is < 6, i.e. row index 5 is excluded and row index 6 is kept. Row index is the 0-based `hour` column (record time, not ICULOS).
- Both are **evaluation-only**: the same frozen models and thresholds, with those septic patients removed from scoring. Non-septic patients are unchanged.
- Metrics **and both RQ1 contrasts** ([[decisions/0013-external-test-set-and-rq1-contrasts]]) are computed with CIs for S1 and S2 in the Phase 3 final run, on `test20`.
- **Prevalence changes across cohorts** (S1 and S2 remove septic patients only), so AUPRC and alert metrics are not comparable across cohorts without it. `n_septic` and `prevalence` are reported for every cohort, and the report places prevalence next to any cross-cohort AUPRC comparison.

## Reasoning
- The cut-off is tied to the scoring rule: from row index 6 on, the full utility window [onset − 12, onset + 3] fits inside the record and the 6 h rolling features are complete.
- Record rows measure the data the model actually saw.
- The hospitals differ in how many septic patients are early (A 23% vs B 29% by (b)), so the cohort choice could itself move the A-vs-B gap; reporting both rows measures that effect instead of assuming it away.

## Consequences
- `src/final_eval.py`: `cohort_mask(meta, cohort)`; `cohort` column in `metrics_<model>.csv` and `differences.csv`; a boundary test (row index 5 vs 6).
- The [[roadmap]] Phase 4 item "Sensitivity: excluding positive-at-entry patients" is delivered in Phase 3 (evaluation-only). Retraining without these patients, if ever wanted, would be a separate Phase 4 decision.

## Links
[[data]] · [[decisions/0004-onset-on-iculos-scale]] · [[decisions/0005-patients-positive-at-entry]] · [[decisions/0013-external-test-set-and-rq1-contrasts]] · [[superpowers/plans/2026-12-15-phase3-models-evaluation]]
