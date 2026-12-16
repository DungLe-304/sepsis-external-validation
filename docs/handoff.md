---
title: Handoff
type: handoff
updated: 2026-12-15
last_agent: claude-code
tags: [handoff]
---

# Handoff

## Last agent
Claude Code, 2026-12-15 (session 4). Phase 3 is complete, with no unfinished work in progress. Tests: 178 passed (`pytest -q`, about 80 s).

## Current objective
Plan [[roadmap]] Phase 4 (explanation and mitigation) with `superpowers:writing-plans`, and wait for Tony's confirmation before writing code. Start from the Phase 4 planning items under Blockers below.

## Done
- **Phase 3** (plan: [[superpowers/plans/2026-12-15-phase3-models-evaluation]], Tasks 1–10; decisions 0013–0017). Details and all numbers are in [[devlog/2026-12-15]] (session 4).
  - Code: `src/utility.py` (checked against the official 2019 scoring code, vendored in `tests/reference/` at commit `467c49b`), `src/evaluate.py`, `src/bootstrap.py`, `src/models.py`, `src/train.py`, `src/final_eval.py`.
  - Frozen models (training 80% only), committed at `4dcd9f0`:
    - LR: C = 1e-3 at both hospitals.
    - LightGBM A: 15 leaves, 186 trees. LightGBM B: 31 leaves, 109 trees. Both use λ 10 and colsample 0.5.
    - `LGBM_THREADS = 4`.
  - Final evaluation: run once (`--n-boot 1000`, no `--force`), logged in `results/frozen/final_eval_run.json`. Tables are in `results/tables/` (`metrics_*.csv`, `differences.csv`, `h1_verdict.csv`, `reliability_*.csv`).
  - Headline, LightGBM, test20, cohort all, AUROC [95% CI]: A→A 0.820 [0.801, 0.838], A→B 0.751 [0.721, 0.778], B→A 0.744 [0.724, 0.764], B→B 0.846 [0.823, 0.868].
  - Imported-vs-local AUROC loss: A→B 0.096 [0.075, 0.120], B→A 0.076 [0.060, 0.092].
  - **H1 is not supported** in either direction, for LightGBM (primary) and LR. Criterion (c), AUROC loss < 0.05, fails everywhere.
  - Docs: artifact contracts in [[data]], output format as built in [[evaluation]] §7, Phase 3 ticked in [[roadmap]].
- Commits: `origin/main` is at `4dcd9f0` (Task 9). Local `main` is **1 commit ahead** (`4b435d0` Phase 3 Task 10), plus the uncommitted wrap-up docs. Tony pushes manually.

## Modified files (last session)
- `src/config.py`, `src/utility.py`, `src/evaluate.py`, `src/bootstrap.py`, `src/models.py`, `src/train.py`, `src/final_eval.py`, `.gitignore`
- `tests/reference/` (vendored official code + licence + README), `tests/conftest.py`, `tests/test_utility.py`, `test_evaluate.py`, `test_bootstrap.py`, `test_models.py`, `test_train.py`, `test_final_eval.py`
- `results/frozen/*.json`, `results/tables/cv_summary.csv`, `oof_reliability_*.csv`, `metrics_*.csv`, `differences.csv`, `h1_verdict.csv`, `reliability_*.csv`
- `docs/decisions/0013`–`0017` (new), `0005` and `0012` (links), `docs/data.md`, `docs/evaluation.md`, `docs/project-brief.md`, `docs/roadmap.md`, `docs/devlog/2026-12-15.md`, `docs/superpowers/plans/2026-12-15-phase3-models-evaluation.md`, `docs/handoff.md`
- Gitignored outputs (not committed): `models/`, `data/processed/predictions/`, `results/dev/`

## Blockers / open questions
**Phase 4 planning items (from Tony, 2026-12-15):**
1. **A→B and B→A fail differently: missed cases vs excess alerts.** Investigate why with SHAP and with the missingness and unit-flag ablations. Supporting numbers (LightGBM, test20, all; `metrics_lgbm.csv`):
   - A→B: patient sensitivity 0.583 [0.522, 0.645] vs 0.860 for the local B→B model.
   - B→A: 71.4% of non-septic patients alerted and 102 episodes per 100 patient-days, vs 39.9% and 63 for the local A→A model.
2. **Early-septic patients account for much of the A→B loss but not B→A.** LightGBM imported-vs-local AUROC loss (`differences.csv`):
   - A→B: 0.096 (all) → 0.064 (S1) → 0.054 (S2).
   - B→A: 0.076 → 0.075 → 0.074.

   Prevalence also falls in S1/S2 ([[decisions/0016-early-septic-sensitivity-cohorts]]).
3. **Monotone recalibration cannot recover AUROC**, because it keeps the ranking. Evaluate recalibration on calibration and utility (the threshold must be re-chosen on the recalibration sample only), and evaluate pooled A+B training on AUROC.
4. **The test sets have been seen.** Phase 4 analyses must be pre-specified in the plan, tuned on the 80% only, and labelled as post-Phase 3 in tables and the report. Reuse the same test20 sets. The Phase 3 run log refuses a rerun without `--force` + reason, and `src.train` refuses to refreeze the Phase 3 records. Phase 4 outputs therefore need their own frozen and output locations, so the Phase 3 artifacts stay intact.

**Carried over for Phase 4:**
- **Missingness ablation:** dropping the `measurement` group still leaves two missingness signals. One is the NaN pattern of the `__last` and rolling columns ([[decisions/0012-missingness-encoding]]). The other is `unit__micu = unit__sicu = 0`, which reveals "unit unknown" ([[decisions/0009-icu-unit-encoding]]). Decide in the plan how that arm removes them (e.g. impute).
- **Planned sensitivity analyses:** A→B with uncorrected Calcium (`build_features(df, skip=("Calcium",))`); an ablation with ICULOS.

**Noted in Phase 3, for the write-up:**
- Both LightGBM fits chose the grid's largest `reg_lambda` (10) and smallest `colsample_bytree` (0.5). The top 3 configurations are within fold noise (gaps ≤ 0.00023 log-loss vs fold SD 0.0012–0.0016).
- Percentile CIs for the distances |intercept| and |slope − 1| behave poorly near 0. For LR A→B, the `cal_intercept_dist` point estimate (0.0011) lies outside its own CI [0.0031, 0.162]. H1 (b) uses these only as point estimates; describe the CIs with care.
- Whole-hospital external results agree with test20 for 90 of 92 metric comparisons (the two exceptions are in the devlog). The two sets are not independent.
- Under perfect separation the calibration slope fit stops at a large finite value. This cannot happen at the cohort sizes used.

**Other:**
- **Memory:** full tuning peaked at a 13.5 GB footprint (8.4 GB RSS) on the 16 GB machine. Close other apps before full runs; Phase 4 pooled training (about twice the rows) may need a memory plan.
- **Runtimes:** tuning took 28 min; the final evaluation took 59.5 min at B = 1,000.
- **`.agents/skills/source-command-session-wrap/SKILL.md`:** untracked and not created by the agent. It wraps the `/session-wrap` command text as a skill, apparently migrated by a tool. Tony decides whether to keep or commit it.
- **Push:** 1 local commit (`4b435d0`) plus the wrap-up docs commit, if made. Tony pushes manually.

## Next steps
1. Tony: review and push `4b435d0`, plus the wrap-up commit if made. Decide on `.agents/`.
2. Plan Phase 4 with `superpowers:writing-plans`:
   - Pre-specify every analysis and its comparison before running anything, covering the four planning items above.
   - Tune on the 80% only, label results as post-Phase 3, and write outputs to locations separate from the Phase 3 artifacts.
   - Settle the missingness-ablation design, then wait for Tony's confirmation.
3. Setup on a new machine:
   - `brew install libomp` (macOS)
   - `pip install -r requirements-lock.txt`
   - `bash scripts/download_data.sh`
   - `python -m src.load`, `python -m src.features`, `python -m src.splits`
   - `python -m src.train` (about 28 min) regenerates the models; `models/` and predictions are gitignored.
