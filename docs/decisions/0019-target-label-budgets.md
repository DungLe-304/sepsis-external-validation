---
title: 0019 — Target-label budgets and repeated draws
type: decision
id: 0019
date: 2026-12-16
updated: 2026-12-17
status: accepted
agent: claude-code
tags: [decision, phase4, mitigation, sampling]
---

# 0019 — Target-label budgets and repeated draws

> **Post-Phase 3 design** ([[decisions/0018-phase4-fix-arms]]).

## Context
A hospital that labels a few charts wants to know how many it needs. The label-based fixes ([[decisions/0018-phase4-fix-arms]]) are therefore evaluated at several label budgets, all on the target's 80% split, which the imported model never saw.

B's 80% has 16,000 patients, 914 of them septic, so a draw of 250 patients has about 14 septic patients. A's 80% has 16,268 patients, 1,432 of them septic.

## Options considered
- **Evaluation design:**
  - **Fold-anchored (chosen):** evaluate on one held-out CV fold and draw the labelled patients from the other 4 folds. All budgets and fixes are then scored on the same patients.
  - Rest-of-80%: the evaluation set changes with n, and 'all' leaves nothing to evaluate.
- **Sampling:** **simple random (chosen)** vs stratified by septic status. A hospital chooses charts before it knows who is septic.
- **Repeats:** 20/5, **50/10 (chosen)**, or 100/20, for label fixes / training-based arms.
- **Draw structure:** independent per budget vs **nested and shared across fixes (chosen; Tony's amendment)**.

## Decision
Approved by Tony, 2026-12-16.

**Budgets and evaluation**
- **Budgets:** n ∈ {250, 1,000, 4,000, all}.
- **Evaluation set:** the target's CV fold k ([[decisions/0010-patient-splits]]), about 3,200 patients. The n patients come from the other 4 folds. 'all' = those 4 folds, about 12,800 patients.

**Draws**
- **Nested, shared permutations:** for each (fold k, draw d), one random permutation of the eligible patients (simple, not stratified; seed from (2027, k, d)). The budgets 250, 1,000 and 4,000 are its first 250, 1,000 and 4,000 patients. The **same permutation serves every fix**: `threshold`, `recal_*`, `pooled_n` and `local_n`.
- **Repeats:**
  - Label fixes: d = 0..9, so 5 folds × 10 draws = 50 repeats per budget.
  - `pooled_n` and `local_n`: d = 0..1 of the same permutations, so 10 repeats.
  - **At n = 'all' (amended 2026-12-17, before any Phase 4 metric was seen; Tony):** every permutation of fold k holds the same patients, so the draws are not distinct repeats. One draw per fold (d = 0) is used at 'all' for the label fixes, `pooled_n` and `local_n`: **5 repeats**. `n_repeats` is reported per budget.

**Fallback rule** (applies to every mean, median and count)
- **Rule:** a fix that cannot be fitted on a draw falls back to the **imported model unchanged, with its original threshold τ_S (gain 0)**. That is what the hospital would actually deploy.
- **The draw stays in** every mean and median, including the 50-draw `test20` mean ([[decisions/0020-phase4-evaluation-protocol]]).
- **Cases:**
  - A draw with 0 septic patients makes **every** label fix fall back, `threshold` included (Tony's amendment).
  - `local_n` falls back when the draw has fewer than 10 septic patients.
- **Reported:** `n_septic` per draw, and `n_fallback` and `n_slope_fallback` per budget, arm and direction.

**`local_n`** (LightGBM trained on the n target patients only)
- **Trees:** chosen by early stopping inside an inner 5-fold StratifiedGroupKFold over the n patients (by septic status; seed from (2027, k, d)), with 100 rounds patience and at most 3,000 trees. The refit on all n patients uses the median best iteration, as in Phase 3.
- **Other hyperparameters** are the local frozen ones. They were tuned on the whole target 80%, including fold k, so **`local_n` is optimistic**.
- **Reported twice:** (1) with fallbacks included (primary), and (2) on successfully fitted draws only, with their count (Tony's amendment). A fallback scores gain 0, but a tiny local model may do worse than the imported one. So **falling back can flatter `local_n` at n = 250**.

**`pooled_n`**
- Uses the frozen pooled hyperparameters and n_iter, fitted unweighted on the full source 80% plus the n drawn target patients.
- **Caveat:** the pooled hyperparameters were selected on OOF scores that cover every target fold, including fold k, so fold-anchored pooled results are mildly optimistic.
- Training-based arms below 'all' are reported on AUROC only, because their threshold could only be chosen on their own training patients.

**Spread reporting** (never called a confidence interval)
- Label fixes below 'all' (50 repeats): mean, median and 2.5–97.5 percentile range, labelled "spread across draws".
- `pooled_n` and `local_n` below 'all' (10 repeats), and **every arm at 'all' (5 repeats, one per fold)**: every point, the median, and the min–max range (no percentiles).
- `n_nan` counts repeats whose gain is undefined (for example a calibration fit that did not converge); they are left out of that row's summary and counted, never dropped silently.
- The spread mixes draw noise with evaluation-fold noise; the report says so.

## Reasoning
- **Fold anchoring** makes every comparison between fixes and budgets paired on the same evaluation patients.
- **Nested, shared draws** cut noise in the budget curves: going from 250 to 1,000 adds patients rather than swapping them. Fixes are compared on the same labelled patients.
- **Fallback to the imported model** keeps the denominator fixed and matches reality: a hospital that cannot fit the fix keeps the model it has. Reporting the fitted-only result shows how much the fallback matters.
- **Simple random sampling** keeps the real risk of a small, unlucky sample in the results.

## Consequences
- `src/label_fixes.py` (`nested_draws`, `fit_fix`, `fit_local_n`, `fit_pooled_n`) and `src/explore.py` (`budget_curves`).
- Frozen draw records store seeds and the sha256 of the drawn IDs, never the IDs themselves (constraint 9).

## Links
[[decisions/0010-patient-splits]] · [[decisions/0018-phase4-fix-arms]] · [[decisions/0020-phase4-evaluation-protocol]] · [[superpowers/plans/2026-12-16-phase4-mitigation]]
