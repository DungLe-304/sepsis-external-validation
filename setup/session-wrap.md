---
description: End-of-session wrap-up following the AGENTS.md session protocol
---

Run the "At session end" steps of the session protocol in AGENTS.md:
1. Run `pytest -q` and report the result.
2. Overwrite `docs/handoff.md` (keep frontmatter and section structure).
3. Write or append `docs/devlog/YYYY-MM-DD.md` from `docs/devlog/_template.md`.
4. Tick finished items in `docs/roadmap.md`.
5. Commit any finished plan task (`Phase N Task M: <summary>`, only after `pytest -q` passes, never `data/`, never push). Suggest a message for other changes, such as the wrap-up docs, and commit those only if Tony asks.
Never invent numbers.
