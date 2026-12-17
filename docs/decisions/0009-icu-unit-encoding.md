---
title: 0009 — ICU unit encoded as MICU / SICU / unknown flags
type: decision
id: 0009
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, features]
---

# 0009 — ICU unit encoded as MICU / SICU / unknown flags

## Context
`Unit1` (MICU) and `Unit2` (SICU) are complementary and, for each patient, either both present or both missing. The unit is unknown for 9,522 patients in A (47%) and 6,095 in B (30%).

## Options considered
1. **Use Unit1/Unit2 as they are, with NaN:** the missing pattern stays implicit, and logistic regression needs imputation.
2. **Three binary flags `unit__micu`, `unit__sicu`, `unit__unknown`:** explicit, model-agnostic, and "unknown" is a real category.

## Decision
Option 2 (approved by Tony, 2026-12-15). **`unit__unknown` belongs to the `measurement` (missingness) feature group**, so the Phase 4 "no measurement/missingness features" ablation removes it. `unit__micu` and `unit__sicu` are in the `static` group.

## Reasoning
Whether the unit was documented is a property of hospital record-keeping, not of the patient's physiology. It is the same kind of signal as lab missingness, so it belongs in the same ablation.

## Consequences
- **Open point for Phase 4:** when only `unit__unknown` is dropped, `unit__micu = unit__sicu = 0` still reveals "unknown". The ablation must either also drop the two flags or show that their effect is negligible. To decide when the Phase 4 plan is written.

## Links
[[decisions/0006-exclude-iculos-time-features]] · [[superpowers/plans/2026-12-15-phase2-features-splits]] · [[devlog/2026-12-15]] · [[decisions/0022-missingness-and-ablation-arms]] (resolves the unit-flag open point)
