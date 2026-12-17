---
title: 0018 — Phase 4 fix arms
type: decision
id: 0018
date: 2026-12-16
status: accepted
agent: claude-code
tags: [decision, phase4, mitigation, rq3]
---

# 0018 — Phase 4 fix arms

> **Post-Phase 3 design.** Everything in Phase 4 was designed after the Phase 3 test results were seen ([[devlog/2026-12-15]]). Every Phase 4 table carries `post_phase3 = True`.

## Context
Phase 3 found a clear external loss. LightGBM imported-vs-local AUROC loss on `test20` is 0.096 [0.075, 0.120] for A→B and 0.076 [0.060, 0.092] for B→A. H1 is not supported in either direction.

The two directions fail differently:
- **A→B misses cases.** Patient sensitivity is 0.58 vs 0.86 for the local model. Calibration is near-OK: intercept 0.10 [−0.05, 0.24], slope 0.87 [0.78, 0.98].
- **B→A over-alerts.** It raises 102 vs 63 alert episodes per 100 patient-days, and 71% of non-septic patients get an alert. Calibration is off: intercept −0.24 [−0.33, −0.14], slope 0.74.

RQ3 asks which inexpensive fixes recover the loss. Here "inexpensive" means a hospital needs no labels, a few labels, or its existing labels.

## Options considered
- **No-label fix:** fixed feature groups defined in advance (chosen) vs a data-driven arm that drops features with large shift (|SMD|) in unlabelled target data. The data-driven arm adds a cutoff choice. Phase 1's SMD table also includes `test20` patients, so it cannot be reused.
- **LR scope:** everything; label fixes only; or **label fixes + pooled (chosen)**. LR builds its missingness indicators inside its pipeline, so LR feature-drop arms would need extra code for a secondary model.
- **Recalibration family:** keep isotonic vs **drop it (chosen)**. Isotonic overfits at 250–1,000 patients, and its ties can shift AUROC slightly.

## Decision
Approved by Tony, 2026-12-16. Arms, both directions S→T:

| Labels | Arm | Retrain | LR |
|---|---|---|---|
| none | `no_missing`: [[decisions/0022-missingness-and-ablation-arms]] | source 80% | no |
| none | `vitals_only`: `select_features(variables=config.VITALS)`, 111 columns | source 80% | no |
| n target patients | `threshold`: τ = `best_threshold` on the n patients' imported scores | no | yes |
| n | `recal_int`: intercept-only recalibration, logit p′ = a + logit p, **keeping the source τ_S** | no | yes |
| n | `recal_int_slope`: logit p′ = a + b·logit p, keeping τ_S | no | yes |
| all | `pooled`: A80 + B80, **unweighted** | joint | yes |
| reference | Phase 3 imported and local models; `local_n` on the 80% only ([[decisions/0019-target-label-budgets]]) | — | — |

- **Slope ≤ 0.** If `recal_int_slope` fits b ≤ 0, the slope is **not applied**. That draw falls back to intercept-only (b = 1), and `n_slope_fallback` is reported per budget and direction.
- **Recalibration plus a re-optimised threshold is not a separate arm.** For b > 0 it produces exactly the alerts of `threshold`. Its utility is reported from `threshold`, its calibration from `recal_*`. A unit test proves the identity.
- **Monotone recalibration cannot change AUROC.** This is stated in the report, not presented as a finding.
- **Pooled training is unweighted, now and later.** Every row counts equally; there will be no target weighting. At n = 250 the target is about 1.5% of the training patients, so little change is expected at small n.
- **Pooled tuning and thresholds.** Pooled uses the Phase 3 grid, early stopping and log-loss selection ([[decisions/0015-tuning-threshold-freeze-protocol]]). Its CV folds join the two hospitals: fold k = A fold k ∪ B fold k, which keeps folds balanced by hospital and by septic status. The early-stopping split is stratified by hospital × septic status. The threshold is chosen **per hospital**, from the pooled OOF scores of that hospital's patients.
- **`vitals_only` columns (111).** For each of the 8 vitals, `__last`, `__hours_since`, `__count24h` and `{mean,min,max,std,slope}{6,12}h` (104 columns), plus `Age`, `Gender`, `HospAdmTime`, `unit__micu`, `unit__sicu`, `score__shock_index`, `score__qsofa_partial`.
  - This is the existing Phase 2 definition. It keeps the vitals' own measurement features, so it is not a missingness ablation.
  - EtCO2 is never observed in A, so its columns are constant there and A's model cannot use them.
- **Internal AUROC.** Every retrained arm's internal AUROC is reported: OOF on the source 80%, and at `test20` as a secondary row.

## Reasoning
- **Fixed groups** keep the no-label arm free of choices made after seeing data. The missingness arm also serves as the H2 ablation.
- **Threshold identity.** `best_threshold` picks among the sample's own scores, and a map with slope > 0 keeps their order. So the alert set on any later data is the same for both routes. Running both would report one result twice.
- **Keeping τ_S** shows what recalibration alone does when the hospital deploys the model's original alert rule.

## Consequences
- [[project-brief]] RQ3 no longer lists isotonic.
- `src/label_fixes.py` and `src/phase4_train.py` implement the arms.
- Measures and verdicts are in [[decisions/0021-phase4-primary-measures-h2-h3]].

## Links
[[project-brief]] · [[roadmap]] · [[decisions/0019-target-label-budgets]] · [[decisions/0020-phase4-evaluation-protocol]] · [[decisions/0022-missingness-and-ablation-arms]] · [[superpowers/plans/2026-12-16-phase4-mitigation]]
