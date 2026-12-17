---
title: 0021 — Phase 4 primary measures and the H2/H3 rules
type: decision
id: 0021
date: 2026-12-16
updated: 2026-12-17
status: accepted
agent: claude-code
tags: [decision, phase4, hypotheses, metrics]
---

# 0021 — Phase 4 primary measures and the H2/H3 rules

> **Post-Phase 3 design** ([[decisions/0018-phase4-fix-arms]]).

## Context
Each fix type acts on a different property. Feature removal and pooling change the ranking. A threshold change only changes which rows alert. Recalibration changes the probabilities but not their order. One primary measure per fix type, fixed in advance, prevents picking the measure with the best story.

H2 and H3 also need checkable rules, as H1 has in [[decisions/0017-evaluation-metrics-and-bootstrap]]. H3's original wording has a half that cannot be tested.

## Options considered
- **Recalibration measure:**
  - **Brier (chosen):** one proper score, and already in the Phase 3 tables.
  - Log-loss: proper, but it is the quantity the recalibration fit minimises.
  - Intercept and slope distances: two numbers, and their percentile CIs behave poorly near 0, which is where a recalibrated model lands.
- **Reference for training-based arms:** **the imported model (chosen)** vs the fraction of the gap closed. The fraction is a ratio with a noisy denominator.
- **H2/H3:** **pre-specified rules (chosen)** vs descriptive only.

## Decision
Approved by Tony, 2026-12-16.

**Primary measures**
- **Gain** = arm − Phase 3 imported model, on the same target patients (paired).
- AUROC for `pooled`, `no_missing` and `vitals_only`.
- Normalized utility for `threshold`.
- Brier for `recal_int` and `recal_int_slope` (at the source threshold τ_S). **Log-loss is reported next to Brier.**
- **Secondary:** all other metrics; arm vs local; and the fraction of the gap recovered, (arm − imported) / (local − imported).

**H3** (decided on `test20`)
- **Original text** (brief, 2026-12-15), kept and marked superseded: *"Recalibration on a small target sample restores calibration but not discrimination; pooled training improves both."*
- **Why it changed** (2026-12-16): monotone recalibration cannot change AUROC, so "but not discrimination" is guaranteed by the math. Only the calibration half is testable.
- **New text:** *"Recalibration on a small target sample (n = 1,000) restores calibration; pooled training improves AUROC without worsening Brier."*
- **Verdicts, per direction:**
  - **(i)** `recal_int_slope` at n = 1,000 has a Brier-gain CI that excludes 0, an intercept CI that covers 0, and a slope CI that covers 1.
  - **(ii)** `pooled` has an AUROC-gain CI that excludes 0, and a Brier-gain point estimate ≥ 0.
  - **Combined:** (i) and (ii).

  Each of the three is reported separately.
- **Sign clarification (2026-12-17; confirmed by Tony, 2026-12-17, before any Phase 4 metric was seen):** gain = arm − imported, so a better Brier is a *negative* Brier difference. Read literally, "(ii) Brier-gain ≥ 0" would require Brier to get worse, which contradicts "without worsening Brier". The rules are therefore implemented as the hypothesis text says:
  - (i) the Brier difference (arm − imported) has a CI **entirely below 0** (Brier improves);
  - (ii) the Brier difference (arm − imported) point estimate is **≤ 0** (Brier does not get worse); the AUROC difference CI is entirely above 0.
- **Stated in advance:** A→B has little miscalibration to fix (imported intercept 0.10 [−0.05, 0.24], slope 0.87 [0.78, 0.98]). So (i) may fail for A→B for lack of room, not because recalibration does not work.
- **Wording:** a CI that covers 0 or 1 is reported as *compatible with* good calibration, not as proof of it.
- **Output:** `h3_verdict.csv` shows the imported intercept and slope (with CIs) next to the recalibrated ones, plus `verdict_i`, `verdict_ii` and `verdict_combined`.
- **Changes made 2026-12-17, before any Phase 4 metric was seen (Tony):**
  - **Calibration spread across draws (descriptive only):** `h3_verdict.csv` adds `recal_intercept_spread_p2_5/_p97_5` and `recal_slope_spread_p2_5/_p97_5`: the 2.5–97.5 percentile range, across the 50 test20 draws at n = 1,000, of the recalibrated intercept and slope computed on the original test sample. It is not a CI and does not enter the verdict rule.
  - **Non-converged calibration fits are never dropped silently:**
    - Point estimate: the draw-averaged intercept and slope are plain means over all 50 draws, so a draw that does not converge on the test sample makes them NaN; they are never computed from the remaining draws. `n_nonconverged` is reported.
    - CI: a bootstrap replicate in which any draw fails is NaN and excluded from the percentiles; `n_boot_excluded` (= B − `n_valid`) is reported.
    - Verdict: if any of the 50 draws fails on the original test sample, H3 (i) is **flagged** (`verdict_i` empty, `verdict_i_flag` explains) instead of being computed; `verdict_combined` is then empty too, unless (ii) fails, in which case it is False.

**H2** (decided on the 80% only)
- **Measurement features** = the 69 `measurement` columns (`__hours_since`, `__count24h`, `unit__unknown`) plus `unit__micu` and `unit__sicu`: 71 features.
- **Denominator:** the default feature set, which excludes ICULOS ([[decisions/0006-exclude-iculos-time-features]]). It has **191** features: 34 last + 69 measurement + 80 rolling + 5 static + 3 score, checked with `select_features` and against the frozen `lgbm_A.json` feature list on 2026-12-16. The measurement share is 71/191 = 37.2%.
  - Tony's amendment said 190. The repo count is 191, and Tony was told.
  - **The denominator is computed in code, never typed in**, and a test asserts that it is 191 with ICULOS absent.
- **(i)** At least 5 of the source model's top-10 features by mean |SHAP| are measurement features. SHAP is computed on its own 80%, out-of-fold ([[decisions/0023-shap-explanation-design]]). The group's share of total mean |SHAP| is reported next to its share of features.
- **(ii)** Both of:
  - The `no_missing` arm's own gap, AUROC(arm local, OOF on the target 80%) − AUROC(arm imported, target 80%), is smaller than the default gap (Phase 3 local OOF − Phase 3 imported). The paired CI (B = 1,000) of (default gap − arm gap) must exclude 0.
  - The arm's imported AUROC is not below the default imported AUROC: paired difference, point estimate ≥ 0, with its CI reported.
- **Verdicts:** (i), (ii) and combined, each reported. Output: `h2_verdict.csv`.

## Reasoning
- **Brier for recalibration.** With the ranking fixed, a change in Brier reflects calibration. Log-loss sits next to it because it weights the tails more.
- **(ii) needs both conditions** so that "the gap shrank" cannot come from a local model that simply got worse. The arm must also not hurt the imported model.
- **Pre-specified rules** keep Phase 4 consistent with how H1 was judged.

## Consequences
- [[project-brief]] §5 updated, with the original H3 kept and links to this note.
- `src/explore.py` (`h2_verdict`) and `src/phase4_eval.py` (`h3_verdict`).

## Links
[[project-brief]] · [[decisions/0017-evaluation-metrics-and-bootstrap]] · [[decisions/0018-phase4-fix-arms]] · [[decisions/0020-phase4-evaluation-protocol]] · [[decisions/0022-missingness-and-ablation-arms]] · [[decisions/0023-shap-explanation-design]]
