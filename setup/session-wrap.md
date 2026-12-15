---
description: End-of-session wrap-up following the AGENTS.md session protocol
---

Run the "At session end" steps of the session protocol in AGENTS.md:
1. Run `pytest -q` and report the result.
2. Overwrite `docs/handoff.md` (keep frontmatter and section structure).
3. Write or append `docs/devlog/YYYY-MM-DD.md` from `docs/devlog/_template.md`.
4. Tick finished items in `docs/roadmap.md`.
5. Suggest a concise English git commit message. Do not commit unless asked.
Never invent numbers.
