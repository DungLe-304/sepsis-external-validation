---
title: 0012 — How missingness is encoded in the features
type: decision
id: 0012
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, features, missingness]
---

# 0012 — How missingness is encoded in the features

## Context
[[project-brief]] §6.3–6.4 asked for "missingness indicators" and "hours since last measurement" per variable. The approved Phase 2 feature set ([[superpowers/plans/2026-12-15-phase2-features-splits]]) has no separate binary indicator columns. The Phase 2 code review pointed out that this change had no decision note. It also noted that missingness can reach a model through several columns, which matters for research question 3 and hypothesis H2 (missingness features and the external gap).

## Options considered
1. **Store a binary indicator per variable in `features.parquet`:** explicit, but it duplicates information already present. `<var>__hours_since` is NaN exactly when the variable has not yet been observed, and `<var>__count24h` = 0 exactly when it was not observed in the last 24 h. It would add 34 columns.
2. **Encode missingness through `__hours_since` and `__count24h`, and leave NaNs in the stored features (chosen):** tree models use the NaNs natively. Logistic regression gets indicators from its own pipeline, e.g. `SimpleImputer(add_indicator=True)`, fitted on training folds only (hard constraint 5).

## Decision
Option 2. `features.parquet` stores no binary indicator columns. Missingness is encoded by `__hours_since` and `__count24h` (group `measurement`) and by the NaNs left in `__last` and rolling columns. The Phase 3 logistic-regression pipeline adds indicator columns during imputation, fitted on training data only.

## Reasoning
- No information is lost: an indicator for "never observed so far" equals `__hours_since` being NaN.
- Imputation must be fitted on training data only (AGENTS.md constraint 5). Doing it inside the model pipeline keeps `features.parquet` free of anything fitted to data.

## Consequences
- **Open point for the Phase 4 missingness ablation** (brief §4 item 3; H2): dropping the `measurement` group (`__hours_since`, `__count24h`, `unit__unknown`) does **not** remove the missingness signal from tree models. The NaN pattern of `__last` and rolling columns still shows whether, and how recently, a variable was measured. The ablation arm must also remove that signal, e.g. by imputing `__last` and rolling columns (fitted on training folds) so a tree cannot split on NaN, or the report must state the limitation. To be decided in the Phase 4 plan, together with the unit-flag overlap from [[decisions/0009-icu-unit-encoding]].
- [[project-brief]] §6.3 and §6.4 were updated to match.
- [[data]] documents the encoding and the caveat.
- **Confirmed by [[decisions/0014-phase3-models]] (2026-12-15):** the Phase 3 LR pipeline is `SimpleImputer(strategy="median", add_indicator=True)` → `StandardScaler` → L2 `LogisticRegression`, fitted on training folds only.

## Links
[[project-brief]] · [[roadmap]] · [[data]] · [[decisions/0006-exclude-iculos-time-features]] · [[decisions/0009-icu-unit-encoding]] · [[decisions/0014-phase3-models]] · [[decisions/0022-missingness-and-ablation-arms]] (resolves the missingness-ablation open point)
