---
title: 0020 — Phase 4 evaluation protocol
type: decision
id: 0020
date: 2026-12-16
status: accepted
agent: claude-code
tags: [decision, phase4, evaluation, protocol]
---

# 0020 — Phase 4 evaluation protocol

> **Post-Phase 3 design.** This note extends [[decisions/0015-tuning-threshold-freeze-protocol]] to Phase 4. It does not change the Phase 3 protocol.

## Context
The `test20` sets were scored in Phase 3. Phase 4 reuses them ([[decisions/0013-external-test-set-and-rq1-contrasts]]), so every Phase 4 comparison must be fixed before `test20` is touched again. Exploration needs a separate home. Phase 3 artifacts must stay intact, and the Phase 3 refusal guards must keep working.

## Options considered
- **Test20 budgets:** **'all' + 1,000 (chosen)**; 'all' only; or every budget.
- **Small-budget draws at test20:** **mean over 50 draws (chosen)** vs one fixed draw.
- **Multiplicity:** **no correction, every pre-specified comparison reported (chosen)** vs Holm within each direction.
- **Cohorts at test20:** **`all` only (chosen)** vs all + S1 + S2.
- **Code-review timing:** before test20 only vs **right after the dev run, plus a short check of the final diff before test20 (chosen; Tony's amendment)**.

## Decision
Approved by Tony, 2026-12-16.

**Two stages**
1. **Exploration on the 80% splits.** Every choice and every exploratory result uses training splits only. Arms are trained on the source 80%. Label fixes are fitted and evaluated as described in [[decisions/0019-target-label-budgets]]. The imported model never saw the target's 80%.
2. **Test20, scored once.** Cohort `all`, B = 1,000, paired patient bootstrap on the target `test20`, CIs not adjusted for multiplicity.
   - **Headline (2 per direction):**
     - H-1: `pooled` vs imported, AUROC.
     - H-2: `threshold` at n = 1,000 vs imported, utility.
   - **Secondary pre-specified comparisons (7 per direction):**
     - `no_missing` vs imported, AUROC (imputation seed 2027, with the range over 5 seeds);
     - `vitals_only` vs imported, AUROC;
     - `threshold` at n = all, utility;
     - `recal_int` at n = all and n = 1,000, Brier and log-loss;
     - `recal_int_slope` at n = all and n = 1,000, Brier and log-loss.
   - **Also secondary:** all other metrics, pooled vs local, each retrained arm's internal AUROC on its own hospital's `test20`, recalibrated intercept and slope, and LR (`threshold`, `recal_*`, `pooled`).
   - **Budgets:** n = all is the full target 80%, about 16,000 patients. n = 1,000 uses 50 nested permutations of the full target 80% (seeds 2027 + d); each permutation's first 1,000 patients form the shared draw for all three label fixes.
   - **Mean over 50 draws:** a fallback draw enters as gain 0. The CI comes from the test-patient bootstrap of the draw-averaged metric. It does **not** include draw-to-draw variation; the 80% spread shows that.
   - The whole-other-hospital secondary table of Phase 3 cannot carry over: Phase 4 fits fixes on the target's 80%.

**Guards**
- **Separate locations:**
  - committed, with no patient IDs: `results/phase4/{frozen,tables,figures}`;
  - gitignored: `models/phase4/` and `data/processed/predictions/phase4/`;
  - dev runs: `results/phase4/dev/`, `models/phase4/dev/`, `data/processed/predictions/phase4/dev/`.
- **Phase 3 untouched:** a committed manifest (`results/phase4/phase3_manifest.json`) holds the sha256 of every Phase 3 artifact. Every Phase 4 runner checks it at start and end.
- **Only `src/phase4_eval.py` loads `test20` patients.** Every other Phase 4 module raises if one reaches it.
- **The same guards as Phase 3** ([[decisions/0015-tuning-threshold-freeze-protocol]]):
  - The run is logged as `started` before any scoring, and a rerun needs `--force` with a written `--reason`.
  - Frozen records and model files are checked by sha256.
  - Every fitting set (arm training IDs, rebuilt label-fix draws) is checked for overlap with `test20`.
  - The Phase 3 imported test scores are recomputed and must equal the saved ones.
- **Frozen plan:** `results/phase4/frozen/test20_plan.json` lists every comparison before the run. The output must match it row for row.

**Labelling.** Every Phase 4 table has `stage` (`explore80` or `test20`) and `post_phase3 = True` columns. The report calls these analyses post-Phase 3.

**Order of work**
1. Development run: 20% training subsample, fold 4 as the test stand-in, no `test20` patient. It shows only pass/fail, runtime, peak memory and donor-pool sizes.
2. `/code-review` of all Phase 4 code, and fixes.
3. Tony's go-ahead.
4. Full 80% runs and freeze.
5. Tony's review. Exploration cannot add or remove `test20` comparisons.
6. A short check of the final diff.
7. `test20`, once.

**Memory:** Phase 3 tuning peaked at a 13.5 GB footprint on 16 GB, and pooled training uses about twice the rows. The dev run measures memory, and the plan lists mitigations if the extrapolated peak exceeds 12 GB.

## Reasoning
- A short headline list keeps the reused test set honest. The full budget curve comes from the 80%, where draws can be repeated freely.
- The run-log, hash and manifest guards make the protocol enforceable rather than a promise, as in Phase 3.
- Reviewing code before the expensive full runs catches bugs while fixing them is still cheap.

## Consequences
- `src/guards.py`, `src/phase4_eval.py`, plus a `--dev` mode in every Phase 4 runner.
- [[evaluation]] gains a Phase 4 section.

## Links
[[decisions/0013-external-test-set-and-rq1-contrasts]] · [[decisions/0015-tuning-threshold-freeze-protocol]] · [[decisions/0019-target-label-budgets]] · [[decisions/0021-phase4-primary-measures-h2-h3]] · [[evaluation]] · [[superpowers/plans/2026-12-16-phase4-mitigation]]
