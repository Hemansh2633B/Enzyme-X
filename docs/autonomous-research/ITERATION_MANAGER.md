# Iteration Manager (Sprint 6E, §19)

`research/iterations.py:IterationManager` wraps EGIR sessions with an
explicit lifecycle. Sessions/iterations/tasks remain the single
persisted representation (no duplicate research state):

```bash
enzyme-x research loop create "<objective>" [--max-tasks N] [--max-llm-calls N]
enzyme-x research loop run <session_id>        # one budget-checked iteration
enzyme-x research loop pause|resume <session_id>
enzyme-x research loop status <session_id>     # + plateau analysis
enzyme-x research loop compare <iter_a> <iter_b>
enzyme-x research loop report <session_id> [--output-dir DIR]
enzyme-x research iterations <session_id>
enzyme-x research gaps [--session ID] [--status S]
```

Lifecycle semantics:

- **create** — session + optional `research_budgets` row.
- **start** — refuses when terminal, paused, or over budget
  (`check_budget` runs *before* the orchestrator; violations raise).
- **pause/resume** — `paused` is a first-class (additive) session
  state; completed iterations are preserved; only paused sessions resume.
- **cancel/finalise** — terminal transitions via orchestrator/manager;
  history is never rewritten.
- **export** — read-only iteration dump (`export_iteration`, API
  `GET /research/iterations/{id}`).

Every consumption event (iterations run, HPC tasks submitted) is
recorded into `research_budgets.consumed` for audit.
