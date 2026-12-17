---
title: 0006 — Exclude ICULOS from default features (record-length shortcut)
type: decision
id: 0006
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, features, leakage, brief-change]
---

# 0006 — Exclude ICULOS from default features (record-length shortcut)

## Context
[[project-brief]] §6.4 lists ICULOS as a feature. The Phase 1 EDA showed that record length depends on the label because of how the challenge built the dataset: non-septic records are ≤ 60 h in 99.97% (A) / 98.8% (B) of patients, and septic records end at most 3 h after onset. As a result, the share of positive rows by ICULOS (from `hourly.parquet`, 2026-12-15) is:

| ICULOS | A | B |
|---|---|---|
| 0–12 | 1.8% | 1.3% |
| 12–24 | 1.4% | 0.7% |
| 24–36 | 1.1% | 0.7% |
| 36–48 | 1.4% | 1.1% |
| 48–60 | 3.7% | 2.7% |
| 60–72 | 14.2% | 7.9% |
| 72–120 | 14.0% | 8.9% |
| 120+ | 14.3% | 8.5% |

## Options considered
1. **Keep ICULOS (as in the brief and the challenge):** comparable with challenge entries, but the model can learn "long stay ⇒ septic", which only holds because of how the records were cut and would not hold in deployment.
2. **Cap ICULOS at 60:** removes the strongest part of the shortcut, but still mixes time with a construction artefact.
3. **Exclude ICULOS from the default feature set, bound the other time-dependent features, and test ICULOS as an ablation:** the main results stay free of the shortcut, and its effect is measured rather than assumed.

## Decision
Option 3 (approved by Tony, 2026-12-15).
- **Default features:** no `ICULOS`. `<var>__hours_since` is capped at 48 h. Measurement counts use the last 24 h (`<var>__count24h`), not cumulative counts.
- **Kept:** `ICULOS` stays in `features.parquet` (feature group `time`) for evaluation and for the **Phase 4 ablation "with ICULOS"**.

## Reasoning
Both hospitals' records were cut the same way, so a time shortcut would work in A and in B alike. It would inflate both internal and external metrics and make the external drop look smaller, which biases RQ1, the main research question.

## Consequences
- **This changes the project brief:** §6.4 now points here.
- **Phase 4:** add the ablation "default features + ICULOS" and report the change in internal and external metrics.
- **Report:** describe this under Methods and Limitations; challenge entries that used ICULOS are not directly comparable.

## Links
[[project-brief]] · [[roadmap]] · [[superpowers/plans/2026-12-15-phase2-features-splits]] · [[devlog/2026-12-15]] · [[decisions/0022-missingness-and-ablation-arms]] (Phase 4 ICULOS ablation)
