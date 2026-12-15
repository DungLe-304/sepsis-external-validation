@AGENTS.md

# Claude-specific notes

## Slash commands
- `/session-wrap` runs the session-end protocol from AGENTS.md. Source file: `setup/session-wrap.md`; install it once by copying it to `.claude/commands/session-wrap.md`.

## Plugins & skills
Core set (use regularly):
- `superpowers:writing-plans`: plan at the start of each phase; wait for Tony's confirmation
- `superpowers:test-driven-development`: tests first (leakage, splits, utility)
- `superpowers:verification-before-completion`: run `pytest -q` and check outputs before calling anything done
- `superpowers:systematic-debugging`: find the root cause before trying a fix
- `data:explore-data`: EDA and dataset-shift profiling (Phase 1)
- `data:statistical-analysis`: SMDs, bootstrap CIs, calibration (Phases 1, 3, 4)
- `dataviz`: figure design; consistent hospital colors, 300 dpi
- `/code-review`: review the diff at the end of each phase
- `/session-wrap`: end-of-session protocol (see AGENTS.md)

Phase 5 only: `anthropic-skills:pdf`, `anthropic-skills:deep-research`, `assignment-fact-checker`.

Never run `/ship` or `/steward` unless Tony explicitly asks.

## Other notes
_None yet._
