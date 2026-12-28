# Execution harness (Milestone H1)

An EGIR-governed execution layer: bounded, checkpointed, policy-gated task runs
over an existing `ResearchSession`, optionally driven by LangGraph or Deep
Agents. EGIR stays the scientific control plane; the harness is the executor.

| Document | Contents |
|---|---|
| [00-design-note.md](00-design-note.md) | Problem, decision, reuse audit, invariants, out-of-scope |
| [01-architecture.md](01-architecture.md) | Layers, data model, lifecycle, what the harness refuses to do |
| [02-tools-and-policy.md](02-tools-and-policy.md) | Tool catalogue, risk classes, gate outcomes, adding a tool |
| [03-engines.md](03-engines.md) | Deterministic / LangGraph / Deep Agents, and their limits |
| [04-checkpoints-and-resume.md](04-checkpoints-and-resume.md) | Checkpoint format, integrity, resume guarantees |
| [05-mcp.md](05-mcp.md) | MCP server: exposed tools, policy, result shape |
| [06-operations.md](06-operations.md) | Install, CLI/API reference, config, runbook, triage |
| [07-production-surface.md](07-production-surface.md) | Milestone 13: CLI vocabulary, versioned API, dashboard "Research Harness", observability |
| [08-deployment-profiles.md](08-deployment-profiles.md) | Core / harness / GPU / Slurm profiles, env vars by name, Docker profiles, TLS/auth, egress, storage, backups |
| [09-operations-runbook.md](09-operations-runbook.md) | Day-two operations: start-of-day checks, approvals, pause/resume, failure modes, upgrade |
| [10-tool-and-mcp-catalogue.md](10-tool-and-mcp-catalogue.md) | Generated tool table (15), MCP servers (9), engines, model licences |
| [11-unsupported-and-unverified.md](11-unsupported-and-unverified.md) | What is not implemented and what was not executed here |
| [12-validation-and-upgrade.md](12-validation-and-upgrade.md) | What was validated, the benchmark snapshot, upgrade and rollback notes |
| [13-terminal-board.md](13-terminal-board.md) | `enzyme-x harness tui`: panels, provenance rules, implementation |

Quick start:

```bash
uv sync --extra dev --extra structure --extra prediction
enzyme-x init
enzyme-x research start "Audit PET/PETase evidence for TPA release"   # prints the session id
enzyme-x harness run <session-id>
enzyme-x harness status <run-id> --json
enzyme-x harness tui                  # live board: readiness, runs, approvals, provenance
```

## Status (2026-12-27)

* Deterministic engine, tool registry, policy, approvals, checkpoints, REST API,
  CLI and MCP surface: implemented, linted, type-checked and covered by offline
  tests (fake providers/transports only).
* LangGraph engine: implemented and tested against langgraph 1.3.x.
* Deep Agents engine: implemented and tested with a fake chat model; **not**
  exercised against a real model provider (no credentials).
* Production surface (Milestone 13): `doctor`/`models`/`events`/`pause`/`reject`/
  `approvals`/`report`/`artifacts`/`mcp`/`demo` CLI commands, 12 new versioned API
  routes, the dashboard "Research Harness" tab, `/metrics` harness counters, and
  compose `harness`/`offline` profiles. Covered offline by
  `tests/unit/test_harness_production.py` and
  `tests/integration/test_harness_production_api_cli.py`.
* Not implemented: HPC submission from the harness, non-stdio MCP transports,
  LangChain interrupt-based approvals, per-role approval routing, remote
  artefact storage. GPU/Slurm/provider-backed paths are documented but were
  **not executed here** — see `11-unsupported-and-unverified.md`.
