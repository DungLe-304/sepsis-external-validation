---
title: 0010 — Patient-level 80/20 split and StratifiedGroupKFold CV
type: decision
id: 0010
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, splits, validation]
---

# 0010 — Patient-level 80/20 split and StratifiedGroupKFold CV

## Context
[[project-brief]] §6.2 requires a patient-level held-out test split per hospital and tuning by group cross-validation on the rest. Septic patients are 8.8% (A) and 5.7% (B), so unstratified folds could vary noticeably in prevalence.

## Options considered
1. **GroupKFold:** groups by patient, but septic prevalence can differ between folds.
2. **StratifiedGroupKFold (groups = patient, stratified by `septic_patient`):** keeps patients whole and prevalence balanced; still correct if the CV is later run on row-level data.

## Decision
Per hospital (approved by Tony, 2026-12-15):
- 80/20 train/test split by patient, stratified by `septic_patient` (`train_test_split`, `random_state = 2027`).
- 5-fold **StratifiedGroupKFold** on the 80% (`shuffle=True`, `random_state = 2027`, groups = `patient_id`).
- Output in `data/processed/splits.parquet` with `patient_id, hospital, septic_patient, split, fold`; fold = −1 for test patients.

## Reasoning
Patient-level grouping prevents the same patient's hours from appearing on both sides (hard constraint 2). Stratification keeps the low prevalence stable across folds, which matters for threshold selection and AUPRC.

## Consequences
- Works with both Phase 3 options for the external test set (the whole other hospital, or its 20%).
- The roadmap and brief now say StratifiedGroupKFold instead of GroupKFold.

## Links
[[project-brief]] · [[roadmap]] · [[superpowers/plans/2026-12-15-phase2-features-splits]]
