---
title: 0005 — Keep patients positive at entry; flag them for a sensitivity analysis
type: decision
id: 0005
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, labels, cohort]
---

# 0005 — Keep patients positive at entry; flag them for a sensitivity analysis

## Context
Some septic patients have SepsisLabel = 1 already in their first recorded row: 203 in A (11% of septic) and 223 in B (20% of septic). Their true onset may lie before the record starts (left-censored), and there is no "before" period in which an early warning could be issued. More broadly, 380 A / 326 B septic patients turn positive by ICULOS 6.

## Options considered
1. **Exclude them from all analyses** — cleaner prediction task, but changes the cohort and makes results less comparable with the challenge and with the deployed-model literature.
2. **Keep them, flag them, and run a sensitivity analysis excluding them** — main results reflect the full population; the effect of these patients is measured, not assumed.

## Decision
Option 2 (approved by Tony, 2026-12-15). `hourly.parquet` has a `positive_at_entry` flag. Headline results use all patients; a sensitivity analysis repeats the key metrics without `positive_at_entry` patients (and, if EDA warrants, without patients positive by ICULOS ≤ 6). Final cut-off to be confirmed after the Phase 1 EDA.

## Reasoning
- The share differs between hospitals (11% vs 20% of septic patients), so the choice can itself shift the A-vs-B gap — exactly what this project must expose rather than hide.
- The official challenge kept all patients; staying comparable is useful.

## Consequences
- Phase 3/4 tables need a "sensitivity: excluding positive-at-entry" row.
- The flag uses the whole stay; it is a cohort descriptor, never a feature.

- **Refined by [[decisions/0016-early-septic-sensitivity-cohorts]] (2026-12-15):** the cut-off is fixed as two evaluation-only cohorts, S1 (exclude positive at entry) and S2 (exclude first positive row index < 6), computed in Phase 3.

## Links
[[data]] · [[decisions/0004-onset-on-iculos-scale]] · [[decisions/0016-early-septic-sensitivity-cohorts]] · [[devlog/2026-12-15]]
