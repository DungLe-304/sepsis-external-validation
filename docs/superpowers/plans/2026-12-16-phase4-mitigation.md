---
title: Phase 4 plan — inexpensive fixes and focused explanation
type: plan
phase: 4
date: 2026-12-16
status: approved
tags: [plan, phase4]
---

# Phase 4 — Inexpensive Fixes for External Loss (+ Focused Explanation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how much of the Phase 3 imported-vs-local loss (LightGBM AUROC 0.096 for A→B, 0.076 for B→A) each inexpensive fix recovers, as a function of how many target-hospital labels it needs. Also explain, in a focused way, why A→B misses cases and B→A over-alerts.

**Architecture:** Two stages. (1) **Explore on the 80% splits:** retrain arms on the source 80%, fit the label-based fixes on nested random draws from the target 80%, and score them on a held-out target fold. (2) **Freeze, review, then score test20 once:** a pre-specified list of comparisons, with run-log guards copied from Phase 3. Phase 3 code paths and artifacts stay byte-identical, and all Phase 4 output goes to separate `phase4` locations.

**Tech stack:** Python 3.13, pandas, numpy, LightGBM (native `pred_contrib` for exact TreeSHAP), scikit-learn, pytest. No new dependencies.

**Spec:** this plan, plus decisions 0018–0023 (written in Task 1). Saved as `docs/superpowers/plans/2026-12-16-phase4-mitigation.md` in Task 1.

## Context
Phase 3 showed a clear external loss, and H1 is not supported (handoff, session 4). The two directions fail differently:
- **A→B misses cases:** patient sensitivity 0.58 vs 0.86 for the local model, at A's threshold. There is little miscalibration: intercept 0.10 [−0.05, 0.24], slope 0.87 [0.78, 0.98].
- **B→A over-alerts:** 102 alert episodes per 100 patient-days vs 63, and 71% of non-septic patients alerted. Risks are too high and too spread: intercept −0.24 [−0.33, −0.14], slope 0.74 [0.68, 0.81].

Main aim (RQ3): which inexpensive fixes recover the loss, and how many target labels they need. Secondary (RQ2/H2): a focused explanation of the two failure patterns. **All Phase 4 analyses are designed after seeing Phase 3 test results.** Every table carries `post_phase3 = True`, and the report says so.

## Settled design (Tony, 2026-12-16; recorded in Task 1)

### Arms (LightGBM primary; LR only where marked), both directions S→T
| Labels | Arm | Retrain? | LR |
|---|---|---|---|
| none | `no_missing`: see *Missingness arm* below | yes, source 80% | no |
| none | `vitals_only`: `select_features(variables=config.VITALS)`, 111 columns (listed below) | yes | no |
| some (n) | `threshold`: new τ = `best_threshold` on the n patients' imported scores | no | yes |
| some (n) | `recal_int`: intercept-only recalibration, **keeping the source τ_S** | no | yes |
| some (n) | `recal_int_slope`: intercept + slope (logistic on logit p), keeping τ_S. **If the fitted slope is ≤ 0, it is not applied:** that draw falls back to intercept-only (b = 1), and `n_slope_fallback` is reported per budget and direction | no | yes |
| all | `pooled`: A80 + B80, **unweighted** (every row counts the same; no target weighting, now or later); Phase 3 grid and budget; joint folds k = A fold k ∪ B fold k; threshold chosen per hospital from pooled OOF | yes | yes |
| reference | Phase 3 frozen imported model; Phase 3 local model (OOF on the 80%; frozen on test20) | — | yes |
| reference (80% only) | `local_n`: LightGBM trained on the n target patients only (tree rule below) | yes, per draw | no |

- **Recalibration with a re-optimised threshold is not a separate arm.** With slope > 0, its alerts are *exactly* those of `threshold`, because `best_threshold` picks among the sample's own scores and a monotone map keeps their order. (The slope fallback guarantees b > 0.) Its utility is reported from `threshold`, and its calibration from `recal_*`. A unit test proves the identity. Monotone recalibration cannot change AUROC; this is stated, not tested as a finding.
- No isotonic recalibration. The brief's RQ3 is updated.
- **`vitals_only` columns (111):** for each of the 8 vitals (HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2), `__last`, `__hours_since`, `__count24h`, and `{mean,min,max,std,slope}{6,12}h` (8 × 13 = 104); plus `Age`, `Gender`, `HospAdmTime`, `unit__micu`, `unit__sicu`, `score__shock_index`, `score__qsofa_partial`.
  - This is the existing Phase 2 definition: it keeps the vitals' own measurement features, so it is not a missingness ablation.
  - In A, the EtCO2 columns are constant because EtCO2 is never observed there, so A's model cannot use them.
- **Internal AUROC of every retrained arm** (`no_missing`, `vitals_only`, `no_unit`, `iculos`, `pooled` per hospital) is reported:
  - on the 80%: OOF on the source 80%;
  - at test20: as secondary rows (`no_missing`, `vitals_only` and `pooled` on their own hospital's test20).

### Missingness arm (`no_missing`)
- **Dropped:** all 69 `measurement` columns (`__hours_since`, `__count24h`, `unit__unknown`) and `unit__micu` and `unit__sicu`. **Also dropped: any variable never observed in the source 80%**, i.e. all EtCO2 columns for the A-trained model (EtCO2 has 0 observations in A's 80%; every other variable has ≥ 100 in both hospitals), and any variable whose complete-donor pool (defined below) has fewer than 100 rows.
- **Joint donor imputation**, fitted on the training rows only (the CV fit rows inside CV):
  - A variable's *block* is `v__last`, plus for vitals its 10 rolling columns.
  - For each (patient, variable), one **donor** is chosen: a source training row whose block is complete (`v__last` observed and ≥ 2 observations in both windows). The choice comes from a seeded hash of (imputation seed, patient_id, variable), so it is constant over the patient's stay and independent of row order and of other patients.
  - **Rules, per row and window:**
    - (a) `v__last` NaN (not yet observed): the whole block is copied from the donor.
    - (b) `v__last` observed, window has 0 observations: the donor's window is shifted so its mean equals the patient's own `v__last`. So mean = own last, min and max = donor's ± shift, std and slope = donor's.
    - (c) Window has 1 observation (mean, min and max observed; std and slope NaN): the donor's window is shifted so its mean equals the observed value.
    - (d) Window has ≥ 2 observations: kept as is.
  - **Only filled values may change.** A window with ≥ 2 observations stays **bit-identical** to the input, and so does every observed `__last`.
    - Clipping applies to filled values only: filled mean, min and max are clipped to the donor pool's range for that column (a monotone map, so min ≤ mean ≤ max still holds).
    - Cross-window consistency (min12h ≤ min6h ≤ max6h ≤ max12h) is enforced by adjusting the **filled** window. A filled 6h window that conflicts with an observed 12h window is clipped into [min12h, max12h]. The 6h mean is the patient's own value, which lies in the 12h window, so the order still holds. If both windows are filled, the 12h window is widened.
  - Rules (b) and (c) replace observed min and max of sparse windows. That is the price of removing the "sparse window" signature, and the report says so.
- **Scores:** SIRS and qSOFA count a missing component as "not met", so they still carry missingness. In this arm, `score__sirs`, `score__qsofa_partial` and `score__shock_index` are **recomputed from the imputed `__last` values** with the existing `features.clinical_scores`.
- **The signal is not claimed to be fully removed.** Two checks:
  - **Detectability:** for each variable, a small LightGBM (100 trees, 15 leaves, default settings otherwise) predicts "block was imputed under rule (a)" (and, for vitals, "6h window had < 2 observations") from the arm's imputed feature matrix. It trains on source folds 0–3 and is evaluated on fold 4, reporting AUROC per variable in `p4_missingness_detectability.csv`. AUROC above 0.5 can also reflect genuine links between physiology and ordering (a lab is ordered when the patient is sick); the report says so.
  - **Imputation seeds:** the arm is trained with seed 2027. Every score (80% and test20) is computed with 5 imputation seeds (2027–2031). **The primary value uses seed 2027.** The min–max range over the 5 seeds is reported next to it.

### Label budgets (80% exploration)
- **Budgets:** n ∈ {250, 1,000, 4,000, all}.
- **Fold-anchored:** the target's CV fold k (about 3,200 patients) is the evaluation set; the labelled patients come from the other 4 folds. 'all' = the other 4 folds (about 12,800 patients).
- **Nested, shared draws:** for each (fold k, draw d), one random permutation (simple, not stratified; seed from (SEED, k, d)) of the eligible patients. n = 250, 1,000 and 4,000 are its first 250, 1,000 and 4,000 patients, so the draws are nested. The same permutation serves every fix (`threshold`, `recal_*`, `pooled_n`, `local_n`).
  - Label fixes use d = 0..9, giving 5 folds × 10 = 50 repeats per budget.
  - `pooled_n` and `local_n` use d = 0..1 of the same permutations, giving 10 repeats.
- **Fallback rule, applied to every mean, median and count:**
  - **Rule:** a fix that cannot be fitted on a draw falls back to the **imported model unchanged** (gain 0). This is what the hospital would actually deploy. The draw stays in every mean and median, including the 50-draw test20 mean.
  - **Cases:**
    - 0 septic patients in the draw: **every** label fix falls back to the imported model with its original threshold τ_S (gain 0). This includes `threshold`.
    - `local_n` with fewer than 10 septic patients falls back.
  - **Counts reported:** `n_septic` per draw, plus `n_fallback` and `n_slope_fallback` per budget, arm and direction.
  - **`local_n` is reported twice:** (1) fallback included (the primary); (2) on successfully fitted draws only, with their count. A fallback scores gain 0, while a tiny local model may do worse than the imported one. So **falling back can flatter `local_n` at n = 250**, and the report says so.
- **`local_n` trees:** chosen by early stopping inside the n drawn patients, with a 5-fold StratifiedGroupKFold over those patients (by septic status; seed from (SEED, k, d)). Patience 100, at most 3,000 trees, and the median best iteration is used for the refit on all n patients, as in Phase 3. Fewer than 10 septic patients means the fallback above.
  - Its other hyperparameters are the **local frozen ones, tuned on the whole target 80% including fold k, so `local_n` is optimistic.**
- **`pooled_n`:** frozen pooled params and n_iter, fitted on the full S80 plus the n drawn target patients. Training is unweighted, so the target makes up about 1.5% of the patients at n = 250, and **little change is expected at small n.**
  - **Caveat:** pooled hyperparameters were selected using OOF scores that cover every target fold, including fold k. Fold-anchored `pooled` results are therefore mildly optimistic.
- **Spread reporting (never called a CI):**
  - Label fixes (50 repeats): mean, median and the 2.5–97.5 percentile range, labelled "spread across draws".
  - `pooled_n` and `local_n` (10 repeats): every point, the median and the min–max range.
  - The spread mixes draw noise with evaluation-fold noise; this is stated.
- **Cohorts on the 80%:** the `pooled` and `no_missing` gains are reported for `all`, S1 and S2 (`final_eval.cohort_mask`; decision 0016). Other arms use `all` only.

### Primary measures (one per fix type)
gain = arm − Phase 3 imported model on the same target patients (paired).
- AUROC for `pooled`, `no_missing`, `vitals_only`.
- Normalized utility for `threshold`.
- Brier for `recal_int` and `recal_int_slope` (at τ_S), with **log-loss reported next to Brier** (computed in the Phase 4 code from per-patient sums; Phase 3's `MetricEngine` is unchanged).
- Secondary: all other metrics, arm vs local, and fraction of the gap recovered = (arm − imported) / (local − imported).

### Test20 (scored once, cohort `all`, B = 1,000, paired patient bootstrap, no multiplicity correction)
- **Headline comparisons (2 per direction, 4 in total):**
  - H-1: `pooled` vs imported, AUROC.
  - H-2: `threshold` at n = 1,000 vs imported, utility.
- **Secondary pre-specified comparisons (7 per direction):** `no_missing` vs imported (AUROC; seed 2027, with the 5-seed range); `vitals_only` vs imported (AUROC); `threshold` n = all (utility); `recal_int` (all, 1,000; Brier and log-loss); `recal_int_slope` (all, 1,000; Brier and log-loss).
- **Also secondary:** other metrics, pooled vs local, the internal AUROC rows, recalibrated intercept and slope, and LR (`threshold`, `recal_*`, `pooled`).
- **Budgets at test20:** n = all means the full target 80% (about 16,000 patients). n = 1,000 uses 50 nested permutations of the full target 80% (seeds `SEED + d`); each permutation's first 1,000 patients form the shared draw for all three label fixes.
  - **Mean over 50 draws.** Unfittable draws enter as gain 0 (fallback rule). The CI comes from the test-patient bootstrap of the draw-averaged metric and excludes draw-to-draw variation; the 80% spread shows that variation.

### H3 (pre-specified; decided on test20)
- **Brief:** the original H3 text is kept, quoted and marked "superseded 2026-12-16". Reason: the AUROC half ("restores calibration but not discrimination") is guaranteed by math, so it is not testable. The new wording: "Recalibration on a small target sample (n = 1,000) restores calibration; pooled training improves AUROC without worsening Brier."
- **Stated in advance:** A→B has little miscalibration to fix (imported intercept 0.10 [−0.05, 0.24], slope 0.87 [0.78, 0.98]). So H3 (i) may fail for A→B for lack of room, not because recalibration does not work.
- **Separate verdicts per direction:**
  - **H3 (i):** `recal_int_slope` at n = 1,000 has a Brier-gain CI that excludes 0, an intercept CI that covers 0, and a slope CI that covers 1.
  - **H3 (ii):** the `pooled` AUROC-gain CI excludes 0, and its Brier gain is ≥ 0 (point estimate).
  - **Combined:** both (i) and (ii).
- **Wording:** a CI that covers 0 or 1 is reported as "**compatible with** good calibration", not as proof of it.
- `h3_verdict.csv` shows the imported model's intercept and slope (with CIs) next to the recalibrated ones.

### H2 (pre-specified; decided on the 80% only)
- **Measurement features** = the 69 `measurement` columns plus `unit__micu` and `unit__sicu`: **71 of the 191 default features (37.2%)**.
  - The default set excludes ICULOS: 34 last + 69 measurement + 80 rolling + 5 static + 3 score = 191 (`select_features`, 2026-12-16; also the length of the frozen `lgbm_A.json` feature list).
  - Tony's amendment gave 190; the repo check shows 191, and Tony was told.
  - **The denominator is never hard-coded.** It is computed as `len(arm_features("default", s))`, and a test asserts that it equals 191 and that `ICULOS` is not in it.
- **H2 (i):** at least **5** of the source model's top-10 features by mean |SHAP| (on its own 80%, out-of-fold; see *Explanation*) are measurement features. The table reports the group's share of total mean |SHAP| next to its share of features (71/191).
- **H2 (ii):**
  - The **`no_missing` arm's own gap**, AUROC(`no_missing` local model, OOF on the target 80%) − AUROC(`no_missing` imported, on the target 80%), is smaller than the default gap (Phase 3 local OOF − Phase 3 imported). The paired CI (B = 1,000) of (default gap − arm gap) must exclude 0.
  - **And** the arm's imported AUROC is **not below** the default imported model's (paired difference, point estimate ≥ 0, with its CI reported).
- **Verdicts:** each of (i) and (ii) separately, plus a combined verdict. Output: `h2_verdict.csv`.

### Explanation (80% only)
- Exact TreeSHAP via `booster.predict(X, pred_contrib=True)` (log-odds), summed by group: last, measurement, unit, rolling, static, score.
- **Out-of-fold rule:** when a model is explained on its own hospital's patients (H2 (i), the global ranking, and the B-on-B comparison below), each patient is explained by the **CV fold model that did not see it**.
  - The 5 fold models of the frozen Phase 3 config are refitted (same params, folds, early-stopping split and seed).
  - A check requires that their predictions equal the saved `oof_lgbm_{h}.parquet` scores.
  - Target-hospital analyses use the frozen Phase 3 models, which never saw those patients.
- **Patient averaging:** SHAP is averaged over the relevant rows within each patient first, then across patients, so every patient counts once.
- **A→B:** the A model on B-80% septic patients, rows with ICULOS − onset ∈ [−12, 3]. Compare patients missed vs detected at τ_A, split by S2 (early-septic) vs later.
- **B→A:** the B model on A-80% non-septic patients, alerted vs not alerted. Compare with the B model's OOF fold models on B-80% non-septic patients.
- **Global:** one top-15 mean |SHAP| ranking figure, A model vs B model (both OOF).
- **Caveats stated in the report:**
  - LightGBM routes NaN in `__last` down a learned default branch, and SHAP credits that to the `__last` feature. The measurement group's share therefore **understates** the role of missingness.
  - SHAP describes the model, not causes in patients or hospitals.

## Global Constraints
- AGENTS.md hard constraints 1–9 apply. `SEED = 2027`; all paths, budgets and arm definitions live in `src/config.py`.
- **Phase 3 untouched:** nothing writes to `results/frozen/`, `results/tables/`, `models/*.txt|joblib` or `data/processed/predictions/*.parquet`. A committed manifest (`results/phase4/phase3_manifest.json`, sha256 of every Phase 3 artifact) is checked at the start and end of every Phase 4 runner.
- **Phase 4 locations:** `results/phase4/{frozen,tables,figures}` (committed; no patient IDs), `models/phase4/`, `data/processed/predictions/phase4/` (gitignored), and dev runs in `results/phase4/dev/`, `models/phase4/dev/`, `predictions/phase4/dev/`.
- **Test20** is loaded only by `src/phase4_eval.py`. Every other Phase 4 module raises if a `split == "test"` patient reaches it.
- No patient IDs in committed files: frozen draw records store seeds and the sha256 of the drawn IDs.
- Every Phase 4 table has the columns `stage` (`explore80` | `test20`) and `post_phase3` (True).
- `pytest -q` passes before every commit; commits use the format `Phase 4 Task N: <summary>` (decision 0011). Never push.

## Review Focus
1. **A drawn target patient also in the evaluation fold or in test20** (a leak that inflates every label-based fix). Tested in Task 4 (draws) and Task 7 (test20 overlap guard).
2. **Random imputer fitted on validation, early-stopping or target rows** (constraint 5), values that depend on later rows (constraint 1), or an inconsistent block (min > mean or mean > max). Tested in Task 3.
3. **Pooled threshold chosen on the mixed A+B OOF instead of per hospital.** Tested in Task 5.
4. **A slope ≤ 0 applied, or an unfittable draw silently dropped from a mean** (it must enter as gain 0 and be counted). Tested in Task 4 and Task 7.
5. **A Phase 4 runner overwriting a Phase 3 artifact, or Phase 3 refusal guards tripping on Phase 4 runs.** Tested in Task 2 (manifest) and Task 5 (output dirs).

---

## File map
- Modify `src/config.py`: Phase 4 paths, `BUDGETS = (250, 1000, 4000, "all")`, `TEST20_BUDGETS = (1000, "all")`, `DRAWS_PER_FOLD_CHEAP = 10`, `DRAWS_PER_FOLD_FIT = 2`, `N_DRAWS_TEST20 = 50`, `IMPUTATION_SEEDS = (2027, ..., 2031)`, `LOCAL_N_MIN_SEPTIC = 10`, `DONOR_POOL_MIN = 100`, `H2_TOP_K = 10`, `H2_MIN_MEASUREMENT = 5`, `ARMS`.
- Modify `src/train.py` with no behaviour change: `load_design(..., features: list[str] | None = None)`; `cv_oof(..., prep=None, return_models=False)`, where `prep` is a callback that returns a per-fold transform fitted on the fit rows and `return_models` is needed for the OOF fold models; and `inner_es_patients(..., strata=("septic_patient",))`.
- Modify `src/evaluate.py`: a public `fit_recalibration` wrapper around `_newton`.
- Create `src/guards.py`: the Phase 3 manifest and the no-test-patient check.
- Create `src/arms.py`: arm feature sets, `DonorImputer` and the detectability check.
- Create `src/label_fixes.py`: recalibration with the slope fallback, the threshold fix, nested draws, the fallback rule, `pooled_n` / `local_n` fits, and the weighted log-loss.
- Create `src/phase4_train.py`: tune and freeze the retrained arms and pooled models.
- Create `src/explore.py`: the 80% exploration, ablations, cohorts, H2, and freezing of the label fixes.
- Create `src/explain.py`: OOF fold-model SHAP tables and figures.
- Create `src/phase4_eval.py`: the one-time test20 run, H3.
- Tests: `tests/test_guards.py`, `test_arms.py`, `test_label_fixes.py`, `test_phase4_train.py`, `test_explore.py`, `test_explain.py`, `test_phase4_eval.py`. Extend `tests/test_no_leakage.py` for the imputer.

Reuse, don't rewrite:
- `train.cv_masks`, `cv_oof`, `select_config`, `ids_sha256`, `file_sha256`, `git_commit`, `load_design`
- `models.lgbm_configs`, `make_lgbm`, `make_logreg`
- `features.select_features`, `clinical_scores`
- `utility.best_threshold`
- `bootstrap.paired_difference`, `_patient_draws`
- `evaluate.MetricEngine`, `calibration`, `discrimination`
- `final_eval.cohort_mask`, `load_frozen`, `training_ids`, `_check_no_overlap`, and the run-log pattern of `run_final_eval`

---

### Task 1: Decision records, doc updates, saved plan (only after Tony approves this plan)
**Files:**
- Create the decision notes, status `accepted`:
  - `0018-phase4-fix-arms.md`: arms, threshold identity, slope fallback, no isotonic, unweighted pooling, `vitals_only` columns.
  - `0019-target-label-budgets.md`: fold-anchored nested shared draws, fallback rule, `local_n` tree rule, optimism caveats, spread reporting.
  - `0020-phase4-evaluation-protocol.md`: explore on the 80%, test20 headline and secondary list, freeze and guards, locations, labelling, dev run → `/code-review` → full runs → final-diff check → test20, mean over draws, no correction, cohorts.
  - `0021-phase4-primary-measures-h2-h3.md`: measures with log-loss, the H2 and H3 rules with separate verdicts, the "compatible with" wording, the A→B caveat.
  - `0022-missingness-and-ablation-arms.md`: donor imputation rules, dropping never-observed variables, recomputed scores, the detectability check, 5 seeds, `no_unit`, `iculos`, `calcium`. Closes the open points in 0009 and 0012.
  - `0023-shap-explanation-design.md`: OOF rule, patient averaging, caveats.
- Modify `docs/project-brief.md`:
  - RQ3: no isotonic.
  - H3: the original text kept, quoted and marked superseded 2026-12-16 with the reason, followed by the new text.
  - H2 and H3: links to their rules.
- Modify `docs/roadmap.md` (Phase 4 items) and `docs/evaluation.md` (Phase 4 section). Add "extended by" links in 0006, 0008, 0009, 0012 and 0015. Bump the `updated:` dates.
- Create: `docs/superpowers/plans/2026-12-16-phase4-mitigation.md` (this plan).
- [ ] Write the notes and edits; check the wikilinks.
- [ ] Run `pytest -q` (expected: 178 passed), then commit `Phase 4 Task 1: decisions 0018–0023 and Phase 4 plan`.

### Task 2: Config, Phase 3 guard and train.py hooks
**Files:** `src/config.py`, `src/guards.py`, `src/train.py`, `tests/test_guards.py`, `tests/test_train.py`
**Produces:**
- `guards.phase3_manifest() -> dict[str, str]`
- `guards.write_manifest(path)`
- `guards.check_phase3_untouched(path) -> None` (raises `RuntimeError` naming the changed files)
- `guards.assert_no_test_patients(meta, splits) -> None`
- `train.load_design(hospital, which, patients=None, features=None)`
- `train.cv_oof(model_name, params, X, meta, folds, prep=None, return_models=False)`
- `train.inner_es_patients(meta, frac, seed, strata=("septic_patient",))`
- [ ] Failing tests:
  - `test_manifest_detects_change`.
  - `test_assert_no_test_patients_raises`.
  - `test_cv_oof_prep_default_unchanged`: identical OOF with `prep=None`.
  - `test_cv_oof_prep_fitted_on_fit_rows_only`.
  - `test_cv_oof_return_models_reproduces_oof`.
  - `test_inner_es_strata_hospital`.
- [ ] Implement; the existing `tests/test_train.py` must pass unchanged.
- [ ] Write and commit `results/phase4/phase3_manifest.json`.
- [ ] `pytest -q`, then commit.

### Task 3: Arm feature sets, donor imputer, detectability
**Files:** `src/arms.py`, `tests/test_arms.py`, `tests/test_no_leakage.py`
**Produces:**
- `arm_features(arm: str, source: str) -> list[str]` for `default`, `no_missing`, `vitals_only`, `no_unit`, `iculos`. For `no_missing` it drops never-observed variables per source; `source` matters only there.
- `measurement_features(feats) -> list[str]` (the 71)
- `DonorImputer(seed).fit(X, meta, feats) -> self`: stores the complete-donor rows per variable from the given rows only.
- `DonorImputer.transform(X, meta, feats) -> np.ndarray`: rules (a)–(d), clipping, cross-window min/max, then recomputes the 3 scores from the imputed `__last` with `clinical_scores`.
- `DonorImputer.to_file(path)` / `from_file(path)`
- `missingness_detectability(X_imp, X_raw, meta, feats) -> DataFrame` (variable, target, AUROC)
- [ ] Failing tests:
  - `len(measurement_features(default)) == 71`; `len(arm_features("default", s)) == 191` with `"ICULOS"` not in it (the H2 denominator); `len(arm_features("vitals_only", s)) == 111`.
  - **Observed values are bit-identical:** windows with ≥ 2 observations and observed `__last` values are unchanged after transform (`np.array_equal` on the float32 bits).
  - **Conflict handling:** a filled 6h window next to an observed 12h window is adjusted into [min12h, max12h], and the 12h values stay bit-identical.
  - `no_missing` for source A has no `EtCO2__*` column, no `measurement` column and no `unit__*` column.
  - `no_unit` drops exactly 3 columns; `iculos` = default + `ICULOS`.
  - Imputer:
    - no NaN remains;
    - min ≤ mean ≤ max in every window, and min12h ≤ min6h ≤ max6h ≤ max12h;
    - under rule (b) the window mean equals the own `__last`;
    - rule (a) values come from one donor row of the fit set;
    - output is unchanged by shuffling rows or dropping other patients;
    - a different imputation seed changes the donors.
  - Scores: a recomputed SIRS uses the imputed values. A patient with missing WBC but an imputed WBC of 15 gets that component met.
  - **Leakage** (in `test_no_leakage.py`): imputed values at hour t are unchanged when the patient's rows after t are removed.
- [ ] Implement, run the tests, then commit.

### Task 4: Label fixes, nested draws, fallbacks
**Files:** `src/evaluate.py`, `src/label_fixes.py`, `tests/test_label_fixes.py`
**Produces:**
- `evaluate.fit_recalibration(y, p, kind) -> tuple[float, float]`
- `label_fixes.fit_fix(arm, meta_n, scores_n, tau_s) -> dict(a, b, tau, slope_fallback, fallback)`. `recal_int_slope` with b ≤ 0 → intercept-only (b = 1), with `slope_fallback=True`. No septic patient in `meta_n` → `fallback=True` for every arm: imported unchanged, a = 0, b = 1, τ = τ_S.
- `label_fixes.apply_fix(fix, scores) -> (scores', tau)`
- `label_fixes.nested_draws(splits, hospital, eval_fold: int | None, n_draws, seed) -> list[np.ndarray]`: one permutation per draw of eligible patient IDs; budget n = prefix `[:n]`; 'all' = the whole permutation.
- `label_fixes.fit_local_n(X, meta, params, seed) -> Booster | None`: early stopping in an inner 5-fold CV, median best iteration; `None` (→ fallback) if fewer than `LOCAL_N_MIN_SEPTIC` septic.
- `label_fixes.fit_pooled_n(X_src, y_src, X_n, y_n, params, n_iter) -> Booster`, unweighted.
- `label_fixes.weighted_logloss(meta, p, w_pat) -> float`
- [ ] Failing tests:
  - Recalibration recovers (−0.5, 0.7) (tolerance 0.02); calibration-in-the-large is 0 after `int`; AUROC is unchanged.
  - **Threshold identity** for b > 0.
  - A forced negative slope gives b = 1 and `slope_fallback=True`.
  - A draw with no septic patient gives `fallback=True` for **every** fix, `threshold` included (τ = τ_S), and a gain of 0 that is still counted.
  - Draws: nested (the 250-prefix ⊂ the 1,000-prefix), disjoint from the eval fold and from test patients, deterministic per seed, not stratified.
  - `fit_local_n` returns `None` below 10 septic patients.
  - `weighted_logloss` matches `sklearn.metrics.log_loss` with weights 1.
- [ ] Implement, run the tests, then commit.

### Task 5: Retrained arms and pooled training (`src/phase4_train.py`)
**Files:** `src/phase4_train.py`, `tests/test_phase4_train.py`
**Produces:**
- `tune_and_freeze_arm(arm, hospital: Literal["A", "B", "AB"], model_name="lgbm", dev=False) -> dict`. The record follows the Phase 3 schema, plus `arm`, `post_phase3`, `imputer_sha256`, `internal_oof_auroc`, and for pooled `thresholds: {"A": τ, "B": τ}`. It also saves the OOF predictions.
- CLI: `python -m src.phase4_train [--dev] [--arms ...] [--models ...]`. It refuses to refreeze once a real Phase 4 eval run is logged, and checks the manifest at start and end.
- Runs: `no_missing`, `vitals_only`, `no_unit`, `iculos` (LightGBM, A and B); `pooled` (LightGBM and LR on AB).
- [ ] Failing tests:
  - Pooled folds: fold k = A fold k ∪ B fold k.
  - Pooled thresholds are chosen per hospital.
  - Pooled has no sample weights.
  - The `no_missing` imputer is fitted on fit rows only (spy).
  - Outputs stay under the Phase 4 dirs, and the manifest is unchanged.
  - The refusal after a logged eval.
- [ ] Implement, run the tests, then commit.

### Task 6: 80% exploration, ablations, cohorts, H2, freeze (`src/explore.py`)
**Files:** `src/explore.py`, `tests/test_explore.py`
**Produces:**
- `budget_curves(model, direction) -> DataFrame`: one row per (fold, draw, budget, arm), with the gains, `n_septic_draw`, `fallback`, `slope_fallback`, written to `p4_explore_budget_draws.csv`. The summary goes to `p4_explore_budget_curves.csv`, with mean, median and the 2.5–97.5 percentiles for the 50-repeat arms, and median, min, max and the points for the 10-repeat arms, plus the counts. The column is named `spread_*`, never `ci_*`. For `local_n`, both the fallback-included summary and the fitted-only summary (with `n_fitted`).
- `arm_results(direction) -> DataFrame`: arms on the target 80% vs imported and vs local (paired bootstrap, B = 200). It includes:
  - internal OOF AUROC per arm;
  - `no_missing` at the 5 imputation seeds (primary = 2027; range);
  - **cohorts `all`, S1, S2 for `pooled` and `no_missing`.**

  Written to `p4_explore_arms.csv`.
- `calcium_sensitivity()` → `p4_explore_calcium.csv`
- `p4_missingness_detectability.csv` (via `arms.missingness_detectability`)
- `paired_gap_difference(meta, s_imp_arm, s_loc_arm, s_imp_def, s_loc_def, n_boot, seed)`
- `h2_verdict(shap_top, arms) -> DataFrame`, with `verdict_i`, `verdict_ii`, `verdict_combined`, `measurement_top10`, `shap_share`, `feature_share` (computed as 71 / len(default features) = 71/191), `gap_diff` + CI, and `imported_auroc_diff` + CI.
- `freeze_label_fixes(model, direction)`: n = all, plus n = 1,000 from 50 nested permutations of the full target 80%, stored with fit results, flags, seeds and ID hashes.
- `freeze_test20_plan()`: writes `test20_plan.json` with the headline and secondary entries above.
- [ ] Failing tests:
  - The gap difference on a tiny frame.
  - The H2 (i) cutoff at 5 and the (ii) requirement that imported is not below default, each switched on and off.
  - A budget row is never evaluated on its own draw.
  - The cohort masks match `final_eval.cohort_mask`.
  - Test patients raise.
- [ ] Implement, run the tests, then commit.

### Task 7: Test20 runner and H3 (`src/phase4_eval.py`)
**Files:** `src/phase4_eval.py`, `tests/test_phase4_eval.py`
**Produces:**
- `run_phase4_eval(n_boot=1000, dev=False, force=False, reason=None)`, following the `run_final_eval` pattern:
  - log `started` before scoring; `--force` needs `--reason`;
  - verify the hashes and the manifest;
  - rebuild every fitting set and raise if any test20 patient is in one;
  - rescore the Phase 3 imported models and assert they equal the saved `test_*.parquet` scores.
- `draw_averaged_difference(meta, base_scores, fixes, metric, n_boot, seed)`:
  - fallback draws enter as gain 0;
  - Brier and log-loss use per-patient sums; utility uses `patient_utilities`;
  - the calibration slope per draw is β_rep / b_d, and the intercept is a 1-D Newton fit.
- Outputs:
  - `p4_test20_comparisons.csv`: columns `comparison_id, tier (headline|secondary), model, direction, arm, budget, metric, gain, ci_low, ci_high, n_valid, n_draws, n_fallback, n_slope_fallback, stage, post_phase3`;
  - `p4_test20_metrics.csv`;
  - `h3_verdict.csv`: `verdict_i`, `verdict_ii`, `verdict_combined`, and the imported and recalibrated intercept and slope with CIs.
- [ ] Failing tests:
  - With 1 draw, `draw_averaged_difference` equals `paired_difference`.
  - A fallback draw lowers the mean gain, as gain 0, and is counted.
  - The slope identity (tolerance 1e-6).
  - The overlap guard.
  - Rerun refusal.
  - H3 (i), (ii) and the combined verdict on synthetic rows.
  - Dev mode never loads test patients.
- [ ] Implement, run the tests, then commit.

### Task 8: SHAP explanation (`src/explain.py`)
**Files:** `src/explain.py`, `tests/test_explain.py`
**Produces:**
- `oof_fold_models(hospital) -> list[Booster]`: refits via `cv_oof(..., return_models=True)` with the frozen config; raises if their OOF predictions do not equal the saved `oof_lgbm_{h}.parquet`.
- `shap_values(booster, X) -> np.ndarray`
- `group_of(feature) -> str`
- `patient_mean_shap(meta, shap, rows) -> DataFrame`: the within-patient mean first.
- `missed_vs_detected(meta, scores, tau) -> pd.Series`
- Tables `p4_shap_a2b.csv`, `p4_shap_b2a.csv` and `p4_shap_top_features.csv` (OOF; it feeds H2 (i) with the group share); figures `results/phase4/figures/shap_*.png` (300 dpi, hospital colours, captions labelled "post-Phase 3").
- [ ] Failing tests:
  - SHAP rows sum to the margin.
  - Every own-hospital patient is explained by the fold model that excludes it.
  - The patient mean comes before the cross-patient mean: a patient with 100 rows does not outweigh one with 2.
  - Missed/detected matches `patient_sensitivity`.
  - Test patients raise.
- [ ] Implement (consult the `dataviz` skill for the figures), run the tests, then commit.

### Task 9: Development run (runtime and memory)
- [ ] Run `/usr/bin/time -l python -m src.phase4_train --dev`, then `python -m src.explain --dev`, `python -m src.explore --dev` and `python -m src.phase4_eval --dev`. The dev run uses a 20% training subsample per hospital, with fold 4 standing in for test.
- [ ] Report only pass/fail checks, wall time per stage, peak memory footprint and donor-pool sizes. No metric values (as in 0015).
- [ ] Extrapolate the full run. Expected:
  - Retrained arms: 4 × about 20 min, plus about 10% for the imputation.
  - Pooled: about 40–60 min.
  - `pooled_n` / `local_n`: 160 fits; `local_n` now has an inner CV, so about 40–50 min.
  - OOF fold-model refits: about 10 min.
  - Test20 run: about 30–60 min.
  - About 5 h in total.
- [ ] **Memory plan, if the extrapolated pooled peak is > 12 GB:**
  - load per hospital as float32 and free the DataFrames;
  - pass index arrays to LightGBM instead of fancy-indexed copies, where possible;
  - build each `lgb.Dataset` with `free_raw_data=True`;
  - run `pooled` alone, with other apps closed.
- [ ] Commit the dev-run fixes. Fixes after the dev run may only address bugs or runtime (recorded in the devlog).

### Task 10: Code review after the dev run, then checkpoint
- [ ] Run `/code-review` on `a816d62..HEAD` (all Phase 4 code).
- [ ] Fix confirmed findings, each with a test, then `pytest -q` and commit `Phase 4 Task 10: code-review fixes`.
- [ ] **Stop: Tony's go-ahead for the full runs** (with the runtime and memory estimate).

### Task 11: Full 80% runs and freeze, then checkpoint
- [ ] Run `python -m src.phase4_train`, then `python -m src.explain`, then `python -m src.explore`. This writes the exploration tables, `h2_verdict.csv`, the label-fix records and `test20_plan.json`.
- [ ] Check the manifest and run `pytest -q`. Commit `results/phase4/frozen/*` and `results/phase4/tables/*`, staged by name.
- [ ] **Stop: Tony reviews the exploration results and the freeze.** Exploration cannot add or remove test20 comparisons.

### Task 12: Final-diff check, then test20 once
- [ ] **Short check of the final diff** since the Task 10 review commit: read it, plus `/code-review` at low effort on that range. Only bug fixes are allowed. If a fix changes a frozen artifact, refreeze and log it in the devlog.
- [ ] Run `pytest -q`, then `python -m src.phase4_eval --n-boot 1000` (no `--force`).
- [ ] Check that the run log shows `completed` and that the Phase 3 manifest is unchanged.
- [ ] Commit `p4_test20_*.csv`, `h3_verdict.csv` and the run log.

### Task 13: Results docs
- [ ] Write the RQ3 results table, with headline comparisons first and the budget-curve figure `p4_budget_curves.png` (spread bands labelled as spread, not CI); the H2/H3 summaries with separate verdicts; and the SHAP figures labelled "post-Phase 3".
- [ ] Update `docs/data.md` and `docs/evaluation.md`, and tick the roadmap.
- [ ] Run `pytest -q`, then commit.

## Execution
Approved by Tony on 2026-12-16 with 4 amendments, all applied above:
1. The denominator is computed and tested (the repo shows 191, not 190).
2. Only filled values change; observed windows stay bit-identical.
3. `local_n` is also reported on fitted draws only.
4. With 0 septic patients, `threshold` falls back too.

**Inline execution, starting with Task 1, with a commit after each task.** **Stop after Task 10** (dev run, code review, fixes) and wait for Tony's go-ahead. Show no metric values from the dev run, and load no test20 patient.

## Verification
- `pytest -q` after every task (178 tests at the start, plus the new ones).
- `check_phase3_untouched` passes at the end of Tasks 9, 11 and 12, and `git status` shows no changes under `results/frozen/` or `results/tables/`.
- The dev run reports pass/fail, runtime, peak memory and donor-pool sizes, and nothing else.
- Test20 is run exactly once (one `completed` entry in the run log). Every row of `p4_test20_comparisons.csv` matches `test20_plan.json`, and none is missing.
