# Kickoff prompt (first session)

Open the project in Claude Code (or Codex / Antigravity) and paste the text below as the first message:

---

Read `AGENTS.md`, then follow its session-start protocol. After that:

1. Read everything in `docs/` (start with `project-brief.md` and `roadmap.md`) and summarize the research question, the study design and the anti-leakage rules.
2. Check the environment: Python version, create `.venv`, install `requirements.txt`.
3. Start **Phase 0** in `docs/roadmap.md`: run `scripts/download_data.sh` and check the file counts for hospital A (20,336) and hospital B (20,000).
4. Read the header of one `.psv` file to confirm the 41 columns, then propose the contents of `src/config.py`.
5. (Claude Code only) Copy `setup/session-wrap.md` to `.claude/commands/session-wrap.md`.

Give me a plan before writing any code for Phase 1, and wait for my confirmation.
