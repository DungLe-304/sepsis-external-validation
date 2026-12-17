---
title: 0022 — Missingness arm and Phase 4 ablations
type: decision
id: 0022
date: 2026-12-16
status: accepted
agent: claude-code
tags: [decision, phase4, missingness, ablation]
---

# 0022 — Missingness arm and Phase 4 ablations

> **Post-Phase 3 design** ([[decisions/0018-phase4-fix-arms]]). This note resolves the open points in [[decisions/0012-missingness-encoding]] and [[decisions/0009-icu-unit-encoding]].

## Context
Dropping the `measurement` group (`__hours_since`, `__count24h`, `unit__unknown`) does not remove missingness from a tree model. Four other routes remain:
- **NaN in `__last`:** the variable has not been observed yet in this stay.
- **NaN in rolling columns:** the window had 0 observations, or for std and slope, fewer than 2.
- **The unit flags:** `unit__micu = unit__sicu = 0` reveals that the unit is unknown.
- **The scores:** SIRS and qSOFA count a missing component as "not met".

In addition, EtCO2 is never observed in A's 80%. A tree can also isolate a median-imputed value as a single spike.

## Options considered
1. **Drop the group and impute randomly from source donors (chosen).**
2. Drop the group and impute the median: a spike survives, so a tree still sees missingness.
3. Drop the group and leave the NaNs: the 0012 caveat stays.

## Decision
Approved by Tony, 2026-12-16, with his amendments on consistency and observed values.

**`no_missing` arm**
- **Dropped:**
  - the 69 `measurement` columns, plus `unit__micu` and `unit__sicu`;
  - any variable never observed in the source 80%: all EtCO2 columns for the A-trained model (0 observations in A's 80%; every other variable has ≥ 100 in both hospitals);
  - any variable whose complete-donor pool has fewer than 100 rows.
- **Joint donor imputation:**
  - **Fit:** on training rows only; inside CV, on the fit rows of each fold (constraint 5).
  - **Block:** a variable's block is `v__last`, plus for vitals its 10 rolling columns.
  - **Donor:** for each (patient, variable), one donor is chosen: a source training row whose block is complete (`v__last` observed and ≥ 2 observations in both windows). The choice comes from a seeded hash of (imputation seed, patient_id, variable), so it is constant over the stay and independent of row order and of other patients. It uses no later rows (constraint 1).
  - **Rules, per row and window:**
    - (a) `v__last` NaN: copy the whole block from the donor.
    - (b) `v__last` observed, window has 0 observations: shift the donor's window so its mean equals the patient's own `v__last`. Min and max shift with it; std and slope are the donor's.
    - (c) Window has 1 observation: shift the donor's window so its mean equals that observation.
    - (d) Window has ≥ 2 observations: keep it.
  - **Only filled values may change.** Windows with ≥ 2 observations and every observed `__last` stay **bit-identical** to the input.
    - Filled mean, min and max are clipped to the donor pool's range for that column. This is a monotone map, so min ≤ mean ≤ max holds.
    - Cross-window order (min12h ≤ min6h ≤ max6h ≤ max12h) is enforced by adjusting the **filled** window only. A filled 6h window next to an observed 12h window is clipped into [min12h, max12h]; its mean is the patient's own value, which lies in the 12h window. If both windows are filled, the 12h window is widened.
  - Rules (b) and (c) replace the observed min and max of sparse windows. That is the cost of removing the "sparse window" signature.
- **Scores:** `score__sirs`, `score__qsofa_partial` and `score__shock_index` are recomputed from the imputed `__last` values with `features.clinical_scores`.
- **The signal is not claimed to be fully removed.**
  - **Detectability:** for each variable, a small LightGBM (100 trees, 15 leaves) predicts "block imputed under rule (a)" from the arm's features. For vitals, a second model predicts "6h window had < 2 observations". Each trains on source folds 0–3 and reports AUROC on fold 4. AUROC above 0.5 can also reflect a genuine link between physiology and ordering (a lab is ordered when the patient is sick).
  - **Imputation seeds:** training uses seed 2027. Scoring uses seeds 2027–2031; seed 2027 gives the primary value, and the min–max over the 5 seeds is reported.

**Other ablations and sensitivity analyses** (80% only, not on `test20`)
- **`no_unit`:** drop the 3 unit flags only. A has 47% unknown units vs 30% in B, so this separates the effect of the unit flags from lab missingness.
- **`iculos`:** the default features plus ICULOS, as promised by [[decisions/0006-exclude-iculos-time-features]].
- **`calcium`:** the frozen Phase 3 A model scored on B-80% features rebuilt in memory with `build_features(..., skip=("Calcium",))`, compared with the corrected features, as promised by [[decisions/0008-calcium-unit-mix]]. Evaluation only; `features.parquet` is unchanged.
- **Tuning:** every retrained arm uses the full Phase 3 grid, early stopping and log-loss selection on the source 80% ([[decisions/0015-tuning-threshold-freeze-protocol]]).

## Reasoning
- Drawing from real donor rows keeps values physiologically plausible and consistent within a block. A constant spike would leak missingness.
- Keeping observed data bit-identical means the arm differs from the default only where data was missing.
- The detectability check and the seed range report how far the removal worked, instead of assuming it did.

## Consequences
- The 0009 and 0012 open points are resolved here.
- `src/arms.py` (`arm_features`, `DonorImputer`, `missingness_detectability`).
- The report names the remaining signal: anything the detectability check finds, plus how sparsely each variable is measured.

## Links
[[decisions/0006-exclude-iculos-time-features]] · [[decisions/0008-calcium-unit-mix]] · [[decisions/0009-icu-unit-encoding]] · [[decisions/0012-missingness-encoding]] · [[decisions/0018-phase4-fix-arms]] · [[decisions/0021-phase4-primary-measures-h2-h3]] · [[data]]
