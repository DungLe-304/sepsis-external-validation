# AGENTS.md — Sepsis External Validation

Single source of truth for every agent (Claude Code, OpenAI Codex, Google Antigravity).
Static rules only. Session state lives in `docs/handoff.md`, never here.

## Project overview
Research project for Tony Le (Data Science, Truman State University), built to support applications for a summer 2027 research position in a lab.
Using the open PhysioNet/CinC Challenge 2019 ICU dataset (hospitals A and B), we build sepsis early-warning models and ask:
**how much does a model degrade when moved to another hospital, and which inexpensive fixes recover the loss?**
Deliverables: a reproducible repo and a 4–6 page research write-up.
Full brief: `docs/project-brief.md`. Plan: `docs/roadmap.md`.

## Language
Everything in the repo is English: replies, plans, code, comments, docstrings, docs, commit messages, figure labels.
Tony may prompt in Vietnamese; understand it, answer in English.

## Tech stack
- Python 3.12+ (lock built on 3.13.7; pinned numpy/scipy/sklearn need ≥ 3.12), virtual env in `.venv`
- pandas, numpy, pyarrow, scikit-learn, xgboost, lightgbm, shap, scipy, statsmodels, matplotlib, seaborn, jupyterlab, pytest
- Optional (Phase 4): torch for GRU/LSTM
- Data: PhysioNet Challenge 2019, CC BY 4.0, downloaded to `data/raw/` (never committed)
- Hardware: M4 MacBook Air, 16 GB RAM. Tree models and logistic regression run on CPU; the optional GRU/LSTM uses PyTorch on the Apple GPU (`mps`).

## Commands
```bash
python -m venv .venv && source .venv/bin/activate
brew install libomp                # macOS only: OpenMP runtime for xgboost/lightgbm
pip install -r requirements-lock.txt   # exact pinned env; requirements.txt lists direct deps
bash scripts/download_data.sh      # needs curl + python3; ~13 min, verifies MD5s
python -m src.load                 # raw .psv -> data/processed/hourly.parquet (to be built in Phase 1)
pytest -q                          # run before declaring any phase done
jupyter lab                        # notebooks/ for EDA and figures only
```
Commands marked "to be built" do not exist yet; do not pretend they run.

## Directory map
```
AGENTS.md            rules for all agents (this file)
CLAUDE.md            Claude-specific notes; imports AGENTS.md
README.md            public research summary
requirements.txt     Python dependencies
scripts/             data download and utility shell scripts
setup/               files to install manually (e.g. Claude slash command)
src/                 pipeline code: config, load, features, splits, models, train, evaluate, shap_analysis
tests/               pytest tests (leakage, splits, utility score)
notebooks/           EDA and figure notebooks; import from src/, no core logic here
data/raw/            original .psv files (gitignored)
data/processed/      parquet outputs (gitignored)
results/tables/      metric CSVs
results/figures/     PNG figures, 300 dpi
reports/             final write-up
docs/                Obsidian vault: brief, roadmap, data, evaluation, references,
                     handoff, devlog/, decisions/, ideas, personal-notes
```

## Coding conventions
- Small, typed, documented functions; readability over cleverness.
- Core logic in `src/`; notebooks only call it.
- All paths, seeds and variable groups come from `src/config.py`. `SEED = 2027`.
- Processed data as parquet; use float32 for large feature matrices.
- Results go to `results/` with deterministic file names; figures in English, consistent hospital colors.
- Never invent results or numbers. If something was not run, say so.

## Hard constraints (methodology)
1. **No future leakage.** Features at hour t use only that patient's rows with ICULOS ≤ t. No backward-fill, centered windows or whole-stay statistics. Enforced by `tests/test_no_leakage.py`.
2. **Split by patient, never by row.** Group splits on patient ID.
3. **6-hour label shift.** `SepsisLabel = 1` starts 6 h before onset; onset = first positive hour + 6.
4. **External test sets stay untouched.** No tuning, threshold selection, imputation or scaling fitted on the external hospital, except the explicit recalibration experiment on a held-out sample.
5. **Fit preprocessing on training data only.**
6. **Report uncertainty:** 95% patient-level bootstrap CIs for headline metrics.
7. **Reproducible:** fixed seeds, pinned dependencies, results regenerated from scripts.
8. **Not a diagnostic tool**; say so in README and report.
9. Never commit patient data (`data/` is gitignored).

## Working with Tony
- Work one roadmap phase at a time; give a short plan before large changes and wait for confirmation.
- Explain the reason for each methodological choice; Tony must defend it to a professor.
- Ask instead of guessing when requirements are unclear.

## Session protocol
**At session start**
1. Read `docs/handoff.md`.
2. Run `git status`.
3. Summarize the current state in 3 bullets before doing any work.

**During work**
- When a design choice is made, create a note in `docs/decisions/` from `docs/decisions/_template.md`, named `NNNN-short-title.md` (next number in sequence), and link it from the devlog.

**At session end (or when Tony says "wrap up")**
1. Run `pytest -q` and report the result.
2. Overwrite `docs/handoff.md` (keep its frontmatter and section structure).
3. Write `docs/devlog/YYYY-MM-DD.md` from `docs/devlog/_template.md` (append a new section if the file already exists).
4. Tick finished items in `docs/roadmap.md`.
5. Commit any finished plan task (see **Commits** below). Suggest a concise English message for other changes, such as the wrap-up docs, and commit those only if Tony asks.

**Commits** (see `docs/decisions/0011-commit-after-each-plan-task.md`)
- After each plan task is finished and `pytest -q` passes, commit it locally with a concise English message: `Phase N Task M: <summary>`.
- Never commit failing code. If `pytest -q` fails, fix it or report it; do not commit.
- Never commit `data/`. Stage files by name (no `git add -A` / `git add .`) and check `git status` before committing.
- Never push. Tony pushes manually.

**Always**
- Never put session state in AGENTS.md.
- Only one agent edits the repo at a time. If `docs/handoff.md` shows another agent's unfinished work, finish or hand it off explicitly.
- Never edit `docs/personal-notes.md` (read-only for agents).
- docs/ is an Obsidian vault: keep YAML frontmatter, use `[[wikilinks]]` between notes, update `updated:` dates.
