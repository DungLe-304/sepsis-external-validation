---
title: 0008 — Calcium below 4 mg/dL is treated as ionized calcium (unit mix)
type: decision
id: 0008
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, cleaning, units, sensitivity]
---

# 0008 — Calcium below 4 mg/dL is treated as ionized calcium (unit mix)

## Context
9,974 of hospital B's 52,013 Calcium values (19%) are below 4 mg/dL, with a median of 1.17. That matches **ionized calcium in mmol/L** (normal ≈ 1.1–1.3), not total calcium in mg/dL (normal ≈ 8.5–10.5). Hospital A has 7 such values among 39,318. A model trained on A would read B's ionized values as severe hypocalcaemia.

## Options considered
1. **Leave the values as they are:** the model sees a unit mix that no clinician would accept.
2. **Convert ionized to total calcium:** there is no reliable conversion without albumin and pH at the same time.
3. **Set Calcium < 4 mg/dL to NaN in both hospitals, and quantify the effect with a sensitivity analysis.**

## Decision
Option 3 (approved by Tony, 2026-12-15). The rule `Calcium` 4–20 mg/dL in [[decisions/0007-cleaning-rules]] applies to **both hospitals**.

## Reasoning
A deployment team would map lab codes correctly before running a model. Removing the mixed-in ionized values gives the fair main comparison. Measuring what happens without the correction shows how much one hidden unit mix can cost, which is a concrete finding for RQ1/RQ2.

## Consequences
- **Sensitivity analysis (added to the Phase 3/4 plan):** evaluate **A → B with uncorrected Calcium** (`clean(df, skip=("Calcium",))` for hospital B's features) and compare with the main A → B result.
- **Report:** name this as an example of a hidden unit mix between hospitals.
- **Applied 2026-12-15:** the 4–20 mg/dL rule set 9,988 B values (9,974 below 4, 14 above 20) and 9 A values to NaN (`results/tables/cleaning_report.csv`).

## Links
[[decisions/0007-cleaning-rules]] · [[roadmap]] · [[devlog/2026-12-15]] · [[decisions/0022-missingness-and-ablation-arms]] (Phase 4 Calcium sensitivity)
