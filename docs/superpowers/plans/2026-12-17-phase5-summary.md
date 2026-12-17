---
title: Phase 5 plan — README summary and light fresh-clone check
type: plan
phase: 5
date: 2026-12-17
status: approved
tags: [plan, phase5]
---

> **Changes Tony made when approving (2026-12-17); they take precedence over the text below:**
> 1. README order: title, one-line answer, main figure and key results first; then question, data, approach, limitations, how to run.
> 2. The plain-words line for A→B gives both sides: more septic patients caught and more non-septic patients alerted.
> 3. MIT `LICENSE` for the code (copyright 2026 Dung C. Le). The README says that the PhysioNet data is not included and is under CC BY 4.0.
> 4. Task 4 also searches the full git history for patient-level data, secrets, credentials and local paths. Tony changes the repo's visibility himself.

# Phase 5 plan: README summary, optional 1-page PDF, light fresh-clone check

## Context
Phase 4 is accepted. Tony has narrowed Phase 5: this is an **independent project** for his resume, not a research paper. The 4–6 page report, the related-work section and the model refit are dropped. The result should be a repo whose README a professor can understand in 3 minutes, and which installs and rebuilds its summary from a fresh clone.

**Limits:** committed results only, no new experiments, no test20 rerun. No GRU/LSTM and no `02_results_figures.ipynb`.

## Task 1: Scope update (docs only)
- `docs/project-brief.md`: "independent project" in §8; §9 deliverables become the repo, the README and the optional 1-page PDF. Research questions, hypotheses and methods stay as they are.
- `docs/roadmap.md`: new goal line and Phase 5 checklist, matching this plan.
- `AGENTS.md`: overview, deliverables, directory map (`reports/`) and constraint 8. Also remove the outdated "to be built" remark.
- `docs/results-phase4.md` line 13: "research project" becomes "independent project". `docs/handoff.md` is rewritten at wrap-up.
- New `docs/decisions/0024-phase5-scope.md`: what was dropped and why.
- Old devlogs, decisions and plans keep their wording, because they are the history.

## Task 2: Summary figure and table, and the clone fix (tests first)
**Problem found:** `python -m src.phase4_report` fails on a fresh clone. Its Phase 3 check also needs the gitignored models and predictions. I confirmed this by simulating a clone.

- **Fix:** `check_phase3_untouched` in `src/guards.py` gets a `committed_only` option that checks only the files under `results/`. Only `src/phase4_report.py` uses it; the training and evaluation runners keep the full check. Tests: it passes without models, and still fails if a committed table changes.
- **New `src/summary.py`**, which reads only committed CSVs and writes to `results/summary/`. It can't use `results/tables/`, because a new file there would trip the Phase 3 check.
  - `auroc_by_hospital.png`: the main figure. One panel per test hospital, showing the imported, pooled and local LightGBM models with 95% CIs.
  - `summary_results.csv`: the source of every number in the README.
- **Label fix:** "Brier gain" becomes "Brier change" in `p4_budget_curves.png`.
- Reuse: `apply_style` (`src/plots.py`), `config.HOSPITAL_COLORS`, `load_tables` (`src/phase4_report.py`).

## Task 3: README (about 600 words before "How to run")
1. **Title and one-line answer**, then "Independent project. Not a medical device."
2. **Question:** how much does a sepsis early-warning model lose at another hospital, and which inexpensive fixes recover it?
3. **Data:** PhysioNet 2019, 40,336 ICU patients, hospitals A and B; sepsis in 8.8% and 5.7% of patients. With the data citation.
4. **Approach**, 4 bullets: past-only features; split by patient; LightGBM as the main model, with logistic regression and clinical rules for comparison; each hospital's 20% test set kept out of training and tuning.
5. **Main figure and key results** (LightGBM, test20, 95% CI):

| AUROC | Imported | Pooled | Local |
|---|---|---|---|
| Hospital B patients (A→B) | 0.751 [0.721, 0.778] | 0.838 [0.813, 0.861] | 0.846 [0.823, 0.868] |
| Hospital A patients (B→A) | 0.744 [0.724, 0.764] | 0.813 [0.795, 0.832] | 0.820 [0.801, 0.838] |

| Pooled vs imported | A→B | B→A |
|---|---|---|
| Utility | +0.143 [0.103, 0.187] | +0.132 [0.102, 0.165] |
| Patient sensitivity | 0.583 → 0.820: +0.237 [0.183, 0.292] | 0.891 → 0.885: −0.006 [−0.039, 0.023] |
| Non-septic patients alerted | 25.0% → 26.5%: +1.5 points [0.3, 2.8] | 71.4% → 47.9%: −23.5 points [−25.2, −21.9] |

   - **In plain words:** for A→B, pooling catches 54 more of 228 septic patients. For B→A, 872 fewer of 3,710 non-septic patients are alerted.
   - **What pooling costs:** it needs all of the new hospital's labels (about 16,000 patients), and its alert threshold is set on them too. It does not beat a local model.
   - **What didn't work:** a new threshold from 1,000 labelled patients gave no utility gain, and removing measurement-pattern features lowered AUROC. Recalibration helped B→A only.
6. **Limitations:** two US hospitals; retrospective; labels derived by algorithm; the fixes were designed after the first test results and reuse the same test patients; CIs not adjusted for multiple comparisons.
7. **How to run:**
   - *Quick, no patient data:* clone, install from `requirements-lock.txt` (the README now points to the wrong file), `pytest -q`, `python -m src.phase4_report`, `python -m src.summary`.
   - *Full pipeline:* link to the docs. It needs the download, and the training and test runners refuse to rerun on purpose.
8. **AI-agent use**, draft for Tony to correct: "AI coding agents (mainly Claude Code) wrote most of the code and documentation under my direction. I chose the question, approved the design decisions and reviewed the results. I am responsible for the content."

**Tony rewrites** the one-line answer, the "in plain words" lines and the AI note in his own words.

## Task 4: Light fresh-clone check
In a temporary folder outside the repo: clone the local repo, create a new environment from the lock file, and run the quick steps above.
- **Pass:** no test fails (tests that need patient data are skipped, and the count is reported), and the rebuilt CSVs show no `git diff`. Figures are compared by eye if their bytes differ.
- **Not covered, and stated in the README:** the Phase 1 and 3 tables, the Phase 4 tables that feed the summary, and the models all need patient data, so this check does not rebuild them.
- Correct the matching sentence in `docs/data.md`.

## Task 5 (optional): 1-page PDF
`reports/summary.html` → `reports/summary.pdf`, printed with the installed Chrome, so nothing new to install. Same figure, a shortened results table, limitations and the repo link. Done only after Tony approves the README text.

## Verification
- `pytest -q` passes before each commit. One local commit per task, no push.
- Every README and PDF number is checked against `summary_results.csv` or the committed CSV it comes from.
- `python -m src.guards` still passes, and both evaluation run logs still show a single run.
- The README is checked as GitHub renders it, and the PDF is checked to be exactly 1 page.

## Stops for Tony
1. After Task 3: review the README text and rewrite your lines.
2. After Task 4: decide whether you want the PDF.
