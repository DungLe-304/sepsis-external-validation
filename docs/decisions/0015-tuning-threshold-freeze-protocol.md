---
title: 0015 — Tuning, threshold and freeze protocol; the test sets are scored once
type: decision
id: 0015
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, tuning, validation, leakage]
---

# 0015 — Tuning, threshold and freeze protocol; the test sets are scored once

## Context
[[AGENTS]] constraints 4–5 forbid fitting anything on the external hospital or the test sets. Phase 3 has several places where test information could leak in silently: early stopping, model selection, threshold choice, repeated "just one more" test evaluations, and a development run that peeks at results. This note fixes the protocol before any model is trained.

## Options considered
1. **Early stopping on the CV held-out fold:** simple, but the OOF predictions of that fold are then slightly optimistic and are reused for selection and threshold choice.
2. **Early stopping on an inner patient split inside the training folds (chosen):** the held-out fold stays untouched, so its OOF predictions are honest.
3. Model selection by AUPRC vs **by log-loss (chosen)**: log-loss rewards calibrated probabilities, which H1 and Phase 4 rely on; AUROC/AUPRC are still reported.

## Decision
Approved by Tony, 2026-12-15 (plan revision 3):
- **Training data only.** Tuning, early stopping, model selection, imputation, scaling and threshold selection use only the training hospital's `split == "train"` patients (its 80%), with the 5 CV folds of [[decisions/0010-patient-splits]].
- **Early stopping (LightGBM):** on log-loss over an inner 10% patient split of the training folds in each CV round (stratified by `septic_patient`, seed 2027), 100 rounds patience, at most 3,000 trees.
- **Model selection (LightGBM and LR):** lowest mean per-fold OOF **log-loss**.
- **Final refit:** on the full 80%; LightGBM uses the median best iteration over the 5 folds (no early stopping on the refit).
- **Threshold:** OOF scores of the chosen configuration are **cast to float32** (the dtype predictions are saved in), then the threshold maximises utility over every distinct score plus **"never alert"** (τ = +∞), with the rule "alert if score ≥ τ". The argmax is taken on the **unnormalised** utility (same argmax whenever the normaliser is positive, and no division by zero on a cohort without septic patients); ties go to the higher τ. Never alert is stored as `threshold: null`, `never_alert: true`.
- **Freeze:** `results/frozen/<model>_<hosp>.json` records params, threshold, n_iter, `at_grid_edge`, the feature list, OOF metrics, `train_ids_sha256` (sha256 of the sorted, newline-joined training patient IDs), the git commit and the sha256 of `features.parquet` and `splits.parquet`. Model files go to `models/` (gitignored). **No patient IDs are written to committed files**; frozen JSON stores only the hash.
- **Scored once.** `src/final_eval.py` scores the test sets once, after the frozen set is complete and the parquet hashes match. Before scoring, it rebuilds each model's training IDs from `splits.parquet`, verifies them against `train_ids_sha256`, and raises if any scored patient is in that set ("whole" scoring applies only to the other hospital). A second run requires `--force` **with a non-empty written reason**; the reason is stored in `results/frozen/final_eval_run.json`, and the agent copies it into that day's devlog in the same session.
- **Development run** (before any full run): a random 20% of *training* patients per hospital; fold 4 serves as the test stand-in and folds 0–3 as CV. It never loads `split == "test"` patients. **Only pass/fail checks, runtime and memory are shown**; no metric values, external results or contrasts. Changes made after it may be justified only by bugs or runtime, and are noted in the devlog.
- **Code review after the development run:** `/code-review` on the Phase 3 diff runs after Task 8; confirmed findings are fixed before the full tuning run (Task 9). Task 10 keeps only a light docs/results check.
- **Safeguards added after the Task 8 code review (2026-12-15):** (1) the run is logged in `final_eval_run.json` with `status: started` *before* any test patient is scored, and set to `completed` at the end, so a run that crashes still counts and a rerun still needs `--force` with a reason; (2) each frozen record stores `model_sha256`, the sha256 of its model file (null for the rules); the model file is written just before its record, the record is written atomically, and `final_eval` refuses a model file whose hash does not match; (3) `src.train` refuses to refreeze (non-dev) once a real final evaluation is logged; (4) `recompute_metrics` checks that the frozen thresholds still reproduce the saved alerts. (5) In `evaluate.py`, a singular Hessian or a failed line search in the calibration fit gives NaN instead of an error or a false convergence.
- **Checkpoints:** Tony gives the go-ahead after the development run + review, and again after the full freeze (with OOF metrics and OOF calibration) before any test set is scored.

## Reasoning
- Every decision that a test result could influence is made, and frozen, before the test result exists. The runtime guards make the protocol enforceable rather than a promise.
- Float32 casting before the threshold sweep guarantees that saved predictions reproduce the same alerts exactly.
- "Never alert" must be a candidate: a model whose alerts cost more than they earn should be allowed to choose silence, and utility = 0 is the honest score for it.
- Hashing the training IDs lets the guard verify `splits.parquet` has not changed without committing patient IDs (constraint 9); the overlap check itself needs the rebuilt IDs, because a hash cannot detect overlap.

## Consequences
- `src/train.py` and `src/final_eval.py` implement this; the tests in [[superpowers/plans/2026-12-15-phase3-models-evaluation]] Tasks 6–7 enforce it.
- Any later change to the grid, the bootstrap size or the protocol requires an amendment to this note before it is applied.

## Links
[[AGENTS]] · [[evaluation]] · [[decisions/0010-patient-splits]] · [[decisions/0013-external-test-set-and-rq1-contrasts]] · [[decisions/0014-phase3-models]] · [[superpowers/plans/2026-12-15-phase3-models-evaluation]] · [[decisions/0020-phase4-evaluation-protocol]] (extends this protocol to Phase 4)
