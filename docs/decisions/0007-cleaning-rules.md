---
title: 0007 — Fixed cleaning rules for impossible values
type: decision
id: 0007
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, cleaning, data]
---

# 0007 — Fixed cleaning rules for impossible values

## Context
The Phase 1 EDA found values that are impossible in their stated unit: FiO2 4000 and −50, FiO2 0.02–0.06 (likely litres/min entered as a fraction), Temp 50 °C and 20.9 °C, BaseExcess 100, HCO3 0, Resp up to 100. Age is capped at 89 in A (de-identification) but goes up to 100 in B.

## Options considered
1. **Clip to range limits:** keeps the rows, but invents values (FiO2 4000 → 1.0 is a guess).
2. **Set impossible values to NaN (treat them as not measured):** no invented values, and the forward fill uses the last plausible value instead.
3. **Ranges fitted to data quantiles:** data-dependent, would have to be fitted on training data only, and would remove real extremes.

## Decision
Option 2 with fixed, domain-based ranges (inclusive), stored in `config.PLAUSIBLE_RANGES` and applied identically to both hospitals by `src/clean.py`:

| Variable | Valid range |
|---|---|
| Temp | 25–45 °C |
| FiO2 | 0.20–1.00 |
| BaseExcess | −40 to 40 mmol/L |
| HCO3 | ≥ 2 mmol/L |
| Calcium | 4–20 mg/dL (see [[decisions/0008-calcium-unit-mix]]) |
| Resp | ≤ 80 /min |

Age is capped at 89 in both hospitals (`config.AGE_CAP`), matching A's de-identification cap. Assay and threshold differences that are plausible values (TroponinI levels, PTT caps of 150 vs 250) are **not** changed; they are reported as hospital differences (pitfall 7 in [[data]]).

## Reasoning
The rules are fixed in advance and not fitted to any data, so applying them to the external hospital does not break hard constraint 4 in [[AGENTS]]. Turning impossible values into NaN matches what a deployment team would do (reject the entry) without inventing measurements.

## Consequences
- `results/tables/cleaning_report.csv` records the number of values set to NaN or capped, per variable and hospital. Result of `python -m src.clean` on 2026-12-15 (hourly rows):

  | Variable | A set to NaN | B set to NaN |
  |---|---|---|
  | FiO2 | 268 | 73 |
  | Temp | 4 | 2 |
  | BaseExcess | 3 | 0 |
  | HCO3 | 2 | 0 |
  | Resp | 0 | 50 |
  | Calcium | 9 | 9,988 |
  | Age (capped at 89) | 0 | 14,978 rows |

- `src/clean.py` takes a `skip` argument so the sensitivity analyses can switch off a rule.

## Links
[[data]] · [[decisions/0008-calcium-unit-mix]] · [[superpowers/plans/2026-12-15-phase2-features-splits]] · [[devlog/2026-12-15]]
