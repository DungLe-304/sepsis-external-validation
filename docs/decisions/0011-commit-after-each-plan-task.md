---
title: 0011 — Commit locally after each plan task; Tony pushes
type: decision
id: 0011
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, workflow, git]
---

# 0011 — Commit locally after each plan task; Tony pushes

## Context
The session protocol in [[AGENTS]] said "Suggest a concise English git commit message. Do not commit unless asked." Each plan task then waited for an explicit "commit it" from Tony, and finished tasks could pile up as one large uncommitted diff. Tony asked on 2026-12-15 to replace that rule.

## Options considered
1. **Commit only when asked (old rule):** Tony controls every commit, but needs an extra round-trip per task and risks mixing several tasks in one commit.
2. **Commit locally after each finished task with passing tests; never push (chosen):** one small, green, revertible commit per task. Nothing leaves the machine without Tony.
3. **Commit and push automatically:** fastest, but publishes work Tony has not reviewed.

## Decision
After each plan task is finished and `pytest -q` passes, the agent commits it locally with a concise English message in the form `Phase N Task M: <summary>`. It never commits failing code, never commits `data/`, and never pushes; Tony pushes manually.

## Reasoning
- One commit per task gives a history that maps one-to-one to the plan, so each step can be reviewed, bisected or reverted on its own.
- The test gate keeps every commit in a working state.
- Keeping the push manual means Tony reviews what becomes public. This matters because the repo supports his lab applications and must never contain patient data (hard constraint 9).

## Consequences
- [[AGENTS]] session protocol: the "Do not commit unless asked" rule is replaced by a **Commits** block. Files are staged by name and `git status` is checked, so nothing under `data/` can be committed by accident.
- `setup/session-wrap.md` and `.claude/commands/session-wrap.md` were updated to match.
- Changes that are not a plan task, such as the session wrap-up docs or this protocol change, still get a suggested message and are committed only when Tony asks.
- The Phase 2 plan's commit rule and Task 7 Step 6 were updated: [[superpowers/plans/2026-12-15-phase2-features-splits]].

## Links
[[project-brief]] · [[roadmap]] · [[handoff]]
