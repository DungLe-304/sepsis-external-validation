---
title: 0023 — SHAP explanation design
type: decision
id: 0023
date: 2026-12-16
status: accepted
agent: claude-code
tags: [decision, phase4, shap, explanation, rq2]
---

# 0023 — SHAP explanation design

> **Post-Phase 3 design** ([[decisions/0018-phase4-fix-arms]]).

## Context
Explanation is secondary to the fixes in Phase 4. It answers two focused questions on the 80% splits:
- Why does the A model miss cases in B, especially early-septic patients?
- Why does the B model over-alert in A?

It also provides H2 (i) ([[decisions/0021-phase4-primary-measures-h2-h3]]).

## Options considered
- **Design:** **focused contrasts plus one global ranking (chosen)** vs global rankings only.
- **Models explained:** **the frozen Phase 3 models only (chosen)** vs also the pooled and missingness arms.
- **Scores on a model's own hospital:** in-sample (the frozen model) vs **out-of-fold (chosen; Tony's amendment)**.

## Decision
Approved by Tony, 2026-12-16.

**Method**
- **SHAP values:** exact TreeSHAP via LightGBM `booster.predict(X, pred_contrib=True)`, in log-odds.
- **Groups:** SHAP is summed by group: last, measurement, unit, rolling, static, score.
- **Out-of-fold rule:** when a model is explained on its own hospital's patients, each patient is explained by the **CV fold model that did not see it**. This applies to H2 (i), the global ranking, and the B-on-B comparison.
  - The 5 fold models are refitted with the frozen Phase 3 config (same params, folds, early-stopping split and seeds).
  - A check requires their predictions to equal the saved `oof_lgbm_{h}.parquet` scores.
  - Target-hospital analyses use the frozen Phase 3 models, which never saw those patients.
- **Patient averaging:** SHAP is first averaged over each patient's relevant rows, then across patients, so every patient counts once.

**Analyses**
- **A→B:** the A model on B-80% septic patients, rows with ICULOS − onset ∈ [−12, 3]. Compare patients missed vs detected at τ_A (the `patient_sensitivity` definition), split by S2 early-septic ([[decisions/0016-early-septic-sensitivity-cohorts]]) vs later.
- **B→A:** the B model on A-80% non-septic patients, alerted vs not alerted. Compare with the B model's OOF fold models on B-80% non-septic patients.
- **Global:** one top-15 mean |SHAP| ranking figure, A model vs B model, both out-of-fold.

**Caveats stated in the report**
- LightGBM sends NaN in `__last` down a learned default branch, and SHAP credits that to the `__last` feature. The measurement group's share therefore **understates** the role of missingness.
- SHAP describes the model's behaviour, not causes in patients or hospitals.

## Reasoning
- In-sample SHAP explains a model on rows it was fitted to, where its alerts are optimistic. Out-of-fold models give the honest view, at the cost of 5 refits per hospital.
- Averaging per patient first stops long stays from dominating.

## Consequences
- `src/explain.py`.
- Figures go to `results/phase4/figures/`, labelled "post-Phase 3".

## Links
[[decisions/0016-early-septic-sensitivity-cohorts]] · [[decisions/0021-phase4-primary-measures-h2-h3]] · [[project-brief]] · [[superpowers/plans/2026-12-16-phase4-mitigation]]
