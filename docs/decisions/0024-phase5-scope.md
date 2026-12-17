---
title: 0024 — Phase 5 scope
type: decision
id: 0024
date: 2026-12-17
status: accepted
agent: claude-code
tags: [decision, phase5, scope]
---

# 0024 — Phase 5 scope: README summary instead of a report

## Context
The brief and roadmap planned a 4–6 page report as the final deliverable. Tony decided on 2026-12-17 that this is an independent project for his resume, not a research paper.

## Options considered
1. **4–6 page report (original plan):** room for methods, related work and discussion, but long to write and unlikely to be read in full by the intended reader.
2. **README as the summary, plus an optional 1-page PDF (chosen):** readable in 3 minutes, sits next to the code, and every number links to a committed table.

## Decision
Set by Tony, 2026-12-17:
- **Deliverables:** the repo, a README that a professor can read in 3 minutes, and an optional 1-page PDF with the same figure.
- **Dropped:** the 4–6 page report, the related-work section, the model refit, `notebooks/02_results_figures.ipynb` and the optional GRU/LSTM.
- **Committed results only:** no new experiments and no test20 rerun.
- **Fresh-clone check, light version:** install, run the tests that need no patient data, and rebuild the summary tables and figures from the committed CSVs.
- **Licence:** MIT for the code. The PhysioNet data is not included and stays under CC BY 4.0.
- **Pre-publication check:** the full git history is searched for patient-level data, secrets, credentials and local paths. Tony changes the repo's visibility himself.

**Addition, set by Tony on 2026-12-17: a project page on GitHub Pages.**
- **One source, two outputs:** `site/index.html` is the web page, and `reports/summary.pdf` is the same page printed with its print CSS (`scripts/print_summary.sh`). This replaces `reports/summary.html`.
- **Numbers:** `tests/test_site.py` compares the page with `summary_results.csv`, and fails if the page was edited without printing the PDF again.
- **Plain HTML and CSS:** no framework, build step, tracking or requests to other sites.
- **Publishing:** `.github/workflows/pages.yml` copies only `site/` and the PDF into the published folder. `/docs` is not used as the Pages source, because it holds the devlogs and notes. Tony changes the GitHub settings himself.

## Reasoning
- The questions, methods and results do not change; only the way they are presented does.
- The light check cannot rebuild the models or the tables that need patient data. The README says so.
- A professor or recruiter can read a web page in 2 minutes without opening the repo. Printing the PDF from the same page means the two cannot show different numbers.

## Consequences
- [[project-brief]] §8–9, [[roadmap]] Phase 5 and AGENTS.md are updated. The hypotheses and pre-specified rules stay as they are.
- Older notes that mention "the report" keep their wording, as a record of the plan at the time. Points they reserve for the report now go in the README or [[results-phase4]].

## Links
[[project-brief]] · [[roadmap]] · [[results-phase4]] · [[superpowers/plans/2026-12-17-phase5-summary]]
