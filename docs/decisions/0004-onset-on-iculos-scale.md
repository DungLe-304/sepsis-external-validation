---
title: 0004 — Define sepsis onset on the ICULOS scale
type: decision
id: 0004
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, labels, data]
---

# 0004 — Define sepsis onset on the ICULOS scale

## Context
The brief defines onset as "first positive hour + 6". A raw scan showed that many records start after ICU admission (first ICULOS > 1): 7,497 patients in A (37%) and 1,296 in B (6%); the latest start is ICULOS 304. For those patients the 0-based row index and ICU time differ, so "hour" is ambiguous.

## Options considered
1. **Row index:** `onset_hour = first positive row + 6` — matches the official scoring code's array view, but is not ICU time for late-starting records.
2. **ICULOS:** `onset_iculos = ICULOS of first positive row + 6` — real hours since ICU admission.

## Decision
Option 2. `hourly.parquet` stores `onset_iculos`; `hour` (row index) is kept separately.

## Reasoning
- The leakage rule in [[AGENTS]] is already written on the ICULOS scale ("rows with ICULOS ≤ t").
- Onset-time distributions and "septic within the first k hours of ICU stay" are only meaningful in ICU time; using row index would bias hospital A (more late starts) relative to B.
- The utility score and lead time depend only on differences between hours; ICULOS has no gaps within a record (verified), so both scales give identical utility.

## Consequences
- Data contract in [[data]] renamed `onset_hour` → `onset_iculos`.
- `src/evaluate.py` (Phase 3) must compare predictions' ICULOS to `onset_iculos`, and `tests/test_utility.py` must check equivalence with the official code.
- Late record start is itself a hospital difference to report in the shift analysis.

## Links
[[data]] · [[roadmap]] · [[devlog/2026-12-15]]
