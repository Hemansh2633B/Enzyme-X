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

Quick start:

```bash
uv sync --extra dev --extra structure --extra prediction
enzyme-x init
enzyme-x research start "Audit PET/PETase evidence for TPA release"   # prints the session id
enzyme-x harness run <session-id>
enzyme-x harness status <run-id> --json
```

## Status (2026-12-27)

* Deterministic engine, tool registry, policy, approvals, checkpoints, REST API,
  CLI and MCP surface: implemented, linted, type-checked and covered by offline
  tests (fake providers/transports only).
* LangGraph engine: implemented and tested against langgraph 1.3.x.
* Deep Agents engine: implemented and tested with a fake chat model; **not**
  exercised against a real model provider (no credentials).
* Not implemented: HPC submission from the harness, non-stdio MCP transports,
  LangChain interrupt-based approvals.
