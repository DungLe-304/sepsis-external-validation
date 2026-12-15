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
Transitive packages (e.g. formulaic and patsy via statsmodels, threadpoolctl via scikit-learn) can change behaviour or numerical results; only a full freeze pins them. Python used: 3.13.7 on macOS arm64 (M4).

## Consequences
- macOS also needs `brew install libomp` for XGBoost/LightGBM (system library, not pip).
- **Minimum Python is 3.12**: the pinned numpy, scipy, scikit-learn, shap, xgboost and contourpy all declare `Requires-Python >= 3.12`. [[AGENTS]] updated from 3.11+ to 3.12+.
- **No pre-releases in the lock.** formulaic declares `wrapt>=1.17.0rc1`, which made pip accept a dev build (`wrapt 2.6.0.dev1`); pinned to the stable `wrapt==2.5.2` instead (found in the Phase 1 code review). After regenerating the lock, check: `grep -E "dev|rc[0-9]" requirements-lock.txt` should print nothing.

## Links
[[roadmap]] · [[devlog/2026-12-15]]
