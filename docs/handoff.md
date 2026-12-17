---
title: Handoff
type: handoff
updated: 2026-12-17
last_agent: claude-code
tags: [handoff]
---

# Handoff

## Last agent
Claude Code, 2026-12-17 (session 6). Phase 4 Task 12 of [[superpowers/plans/2026-12-16-phase4-mitigation]] is done: the test20 evaluation ran once and completed. The agent stopped there, as Tony asked. Tests: 277 passed (`pytest -q`, about 115 s).

## Current objective
**Tony reviews the test20 results.** Task 13 (results docs) starts only after his go-ahead.

## Done
- **Final-diff check** since `b80dc51`: one bug fixed (`82e7a32`, `explore.summarise_curves` with all-undefined repeats). No frozen artifact or comparison changed.
- **Test20 scored once** (`python -m src.phase4_eval --n-boot 1000`, no `--force`, about 66 min):
  - The run log has one entry, `completed`, and all 36 planned comparisons are present in plan order.
  - The Phase 3 manifest matches, with 0 fallbacks and 0 non-converged fits.
- **Headline results** (LightGBM, gain vs imported, 95% CI, not adjusted for multiplicity; full numbers in [[devlog/2026-12-17]], Session 6):
  - **H-1 `pooled`, AUROC:** A→B +0.088 [0.070, 0.110]; B→A +0.069 [0.056, 0.083].
  - **H-2 `threshold` at n = 1,000, utility:** A→B −0.006 [−0.019, 0.006]; B→A +0.002 [−0.012, 0.017]. Null in both directions.
- **H3 verdicts:**
  - A→B: (i) False, (ii) True, combined **False**.
  - B→A: (i) True, (ii) True, combined **True**.
- **H2** (80%, Task 11): not supported in either direction.

## Modified files (last session)
- Committed in `82e7a32`: `src/explore.py`, `tests/test_explore.py`.
- Committed with Task 12: `results/phase4/tables/p4_test20_comparisons.csv`, `p4_test20_metrics.csv`, `p4_test20_levels.csv`, `h3_verdict.csv`; `results/phase4/frozen/phase4_eval_run.json`.
- **Not committed (wrap-up docs, Tony decides):** `docs/devlog/2026-12-17.md`, `docs/handoff.md`.
- Gitignored output: `data/processed/predictions/phase4/test20_scores_{A,B}.parquet`.

## Blockers / open questions
- **Test20 is spent for Phase 4.** Do not rerun `src.phase4_eval`; the guard refuses without `--force --reason`.
- **Write-up caveats from test20:**
  - H3 (i) fails for A→B on Brier only: it gets slightly worse (+0.00004, CI above 0). 0021 stated in advance that A→B had little room.
  - H3 (i) for B→A holds for the mean over 50 draws. A single draw of 1,000 patients varies (slope spread 0.84 to 1.12).
  - The `threshold` fix trades sensitivity against false alarms, so utility barely moves.
  - `pooled` is slightly below local for A→B: AUROC −0.008 [−0.015, −0.001].
  - The `no_missing` 5-seed range is wider on test20 than on the 80%, and seed 2027 is the worst of the five for A→B.
- **Write-up caveats from the 80%** (in the decision notes):
  - `pooled` and `local_n` are optimistic, and `local_n` at n = 250 is flattered by fallbacks.
  - The detectability AUROC partly reflects physiology.
  - SHAP understates missingness.
- **`shap_top_features.png` title:** it says "Top-15", but it shows the union of both models' top 15 (24 features). Retitle in Task 13.
- **Memory:** a full `phase4_train` run peaked at 18.8 GB on the 16 GB machine. Run any refreeze per arm (`--arms`).
- `.agents/` is now gitignored, so `.agents/skills/source-command-session-wrap/SKILL.md` no longer shows as untracked.

## Next steps
1. Tony: review `p4_test20_comparisons.csv`, `h3_verdict.csv` and [[devlog/2026-12-17]] (Session 6). Commit the wrap-up docs and push when ready.
2. On go-ahead, Task 13: RQ3 results table (headline first), budget-curve figure (spread, not CI), H2/H3 summaries, SHAP figure titles; update [[data]], [[evaluation]] and [[roadmap]]. The roadmap's H3 and test20 items are still unticked, because the plan puts that in Task 13.
3. Then `pytest -q`, `/code-review` of the Phase 4 diff, and Phase 5 planning.
