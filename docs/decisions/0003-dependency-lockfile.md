---
title: 0003 — Pin exact dependency versions in requirements-lock.txt
type: decision
id: 0003
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, reproducibility]
---

# 0003 — Pin exact dependency versions in requirements-lock.txt

## Context
Hard constraint 7 in [[AGENTS]] requires pinned dependencies, but `requirements.txt` only gives lower bounds (`pandas>=2.2`, ...). A fresh install on 2026-12-15 resolved to pandas 3.1.2, numpy 2.5.5, xgboost 3.4.1, which a future install may not reproduce.

## Options considered
1. **Pin exact versions in `requirements.txt`** — one file; loses the readable list of direct dependencies.
2. **Keep `requirements.txt` as the human-readable list and add `requirements-lock.txt` from `pip freeze`** — exact environment (all 120 packages, incl. transitive) is reproducible; direct deps stay readable.

## Decision
Option 2. Reproduce results with `pip install -r requirements-lock.txt`; edit `requirements.txt` when adding a dependency, then regenerate the lock with `pip freeze > requirements-lock.txt`.

## Reasoning
Transitive packages (e.g. numba via shap) can change numerical results; only a full freeze pins them. Python used: 3.13.7 on macOS arm64 (M4).

## Consequences
- macOS also needs `brew install libomp` for XGBoost/LightGBM (system library, not pip).
- The lock is platform-specific in principle; all listed packages ship wheels for macOS arm64 and Linux x86_64.

## Links
[[roadmap]] · [[devlog/2026-12-15]]
