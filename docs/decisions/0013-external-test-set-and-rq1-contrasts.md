---
title: 0013 — External test set and the two RQ1 contrasts
type: decision
id: 0013
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, evaluation, validation]
---

# 0013 — External test set and the two RQ1 contrasts

## Context
[[project-brief]] §6.2 left open whether "external" means the whole other hospital or its held-out 20%. `splits.parquet` supports both ([[decisions/0010-patient-splits]]). RQ1 also needs a precise definition of "degradation": the brief compares a model's external performance with its internal one, but those two numbers come from different patients.

## Options considered
**External test set**
1. **Whole other hospital as primary:** 5× more patients (B: 20,000 with 1,142 septic vs 4,000 with 228), so CIs are narrower. But internal and external results are then on different patient sets, and Phase 4 recalibration/pooled training must take target-hospital data from somewhere, which would change the test set between phases.
2. **Other hospital's held-out 20% as primary, whole hospital as secondary (chosen):** the same 4,000 B patients serve as test set for A→B and B→B, so the two can be compared on identical patients. Phase 4 draws target data from the 80%, so the 20% stays the test set through Phases 3–4.

**RQ1 contrast**
1. **Same-model drop:** A→A vs A→B (the brief's wording). Different patients; mixes the model's transfer with how hard each test set is (prevalence 8.8% vs 5.7% alone moves AUPRC).
2. **Imported vs local:** A→B vs B→B on the same B test patients. Isolates where the model was trained — the question a hospital deciding whether to import a model faces.

## Decision
Approved by Tony, 2026-12-15:
- **Primary external test set:** the other hospital's held-out 20% (`test20`).
- **Secondary:** the whole other hospital (`whole`), **for the external cells (A→B, B→A) only**, in a supplementary table from the same final run. Internal cells use `test20` only, because "whole" would include the model's own training patients.
- **Both RQ1 contrasts are reported, each with a 95% CI:**
  - **Primary:** imported vs local on the same patients (A→B vs B→B on B-test; B→A vs A→A on A-test), **paired** patient bootstrap.
  - **Secondary:** same-model drop (A→A vs A→B; B→B vs B→A), **unpaired** bootstrap with independent resampling per test set.
- **AUROC is the primary metric for both contrasts; all other metrics are secondary** (see [[decisions/0017-evaluation-metrics-and-bootstrap]]).

## Reasoning
- Paired comparisons on identical patients remove between-sample noise and test-set difficulty from the primary contrast.
- Keeping one test set across Phases 3 and 4 makes "before vs after recalibration / pooling" comparisons paired as well.
- The same-model drop is kept because the brief and most of the literature report it; its confounding with test-set difficulty is stated in the report.
- Fixing the primary metric before any result is seen prevents choosing the metric that shows the largest gap.

## Consequences
- `src/final_eval.py` scores each frozen model on its own `test20`, the other hospital's `test20`, and the whole other hospital; a run-time check guarantees that no scored patient was in that model's training set ([[decisions/0015-tuning-threshold-freeze-protocol]]).
- `results/tables/differences.csv` carries `contrast`, `direction`, `cohort`, `paired` and `primary_metric` columns.
- [[project-brief]] RQ1 (§4) and §6.2 updated.

## Links
[[project-brief]] · [[evaluation]] · [[decisions/0010-patient-splits]] · [[decisions/0017-evaluation-metrics-and-bootstrap]] · [[superpowers/plans/2026-12-15-phase3-models-evaluation]]
