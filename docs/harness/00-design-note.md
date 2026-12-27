# Design note — Deep Agents + LangGraph execution harness over EGIR

Status: implemented (Milestone H1). Scope owner: `src/enzyme_x/harness/`.

## Problem

Phase 4 already provides a complete, deterministic research control plane (EGIR):
`ResearchOrchestrator` owns sessions/iterations/tasks/budgets, gap detection,
planning, retrieval, extraction, verification, governance and provenance.
What it does **not** provide is a general *task-execution* substrate: a way to
run a bounded, inspectable sequence of tool calls, checkpoint it, resume it
after a crash, pause it for human approval, and let an optional LLM agent
(Deep Agents / LangGraph) drive or delegate those calls — without letting that
agent become a second source of scientific truth.

## Decision

Add one new optional-execution package, `enzyme_x.harness`, with:

1. **A typed tool registry** (`harness/tools.py`, `harness/toolset.py`). Every
   tool is a thin adapter whose `service` field names the canonical Python
   function it calls (`enzyme_x.research.gaps.detect_gaps`, …). Tools are the
   only way an agent can touch science, and the same registry is reused by the
   CLI, API, LangGraph engine, Deep Agents adapter and the MCP server, so no
   scientific operation has two implementations.
2. **A policy gate** (`harness/policy.py`). Risk classes (read-only,
   staged write, governance-gated, expensive compute, external submission,
   destructive) decide allow / require-approval / deny; network access,
   budgets and tool allow-lists are explicit. Promotions and costly jobs are
   never available to an automatic loop.
3. **A step machine** (`harness/engine.py`). One implementation of “execute
   the next planned step, record provenance, enforce budget, stop for
   approval”; the deterministic engine and the LangGraph engine both call it.
4. **A checkpoint store** (`harness/checkpoint.py`). Filesystem JSON records
   under `<data_dir>/derived/harness/checkpoints/<run_id>/`, checksummed,
   atomically written, path-confined. LangGraph adds its own SQLite graph
   checkpoints at `<root>/langgraph/<run_id>.sqlite`; the harness record stores
   only run metadata and step ids.
5. **Optional engines.** `harness/langgraph_engine.py` (LangGraph `StateGraph`
   + checkpointer) and `harness/deep_agent.py` (Deep Agents with the harness
   tools, all built-in filesystem/shell tools removed, in-memory backend,
   deny-all filesystem permissions). Approval gating is enforced inside the
   registry rather than via LangChain interrupts, so a gated tool returns an
   `awaiting_approval` payload the model cannot bypass. Both are lazy imports: a
   core install has neither, and `capabilities()` reports them honestly as
   unavailable.
6. **A persistence layer** (`database/harness_models.py`): `harness_runs`,
   `harness_steps`, `harness_tool_invocations`. `harness_runs.session_id` is a
   **non-null FK** to `research_sessions`, so no harness run can exist without
   an EGIR session, and every run-state transition is also written to the EGIR
   `research_events` stream. These tables hold execution telemetry and
   provenance only — never proteins, experiments, evidence claims or model
   state. Approvals are EGIR `research_decisions`; there is no parallel
   governance store.

## Reuse (audited, not reimplemented)

| Harness tool | Canonical implementation |
|---|---|
| `research.session_overview`, `research.knowledge_indicators` | `ResearchOrchestrator.session_summary`, `research.scoring.all_indicators` |
| `research.detect_gaps` | `research.gaps.detect_gaps` + `persist_gaps` |
| `research.plan_questions` | `research.planning.plan_questions` |
| `research.search_literature` | `research.retrieval` + Phase 1 `IngestionService` (metadata only) |
| `research.verify_pending_claims`, `research.verify_claim` | `research.verification.verify_and_audit` |
| `research.list_open_gaps`, `research.list_pending_claims` | `ResearchRepository.gaps_for` / `claims_for` (read-only) |
| `evidence.review_claim`, `evidence.apply_claim` | `research.governance.review_claim` / `apply_claim` |
| `research.run_iteration` | `ResearchOrchestrator.run_iteration` |
| `protein.describe` | `research_agents.agents.protein_context` (read-only Phase 2 context) |
| `prediction.dataset_status`, `prediction.model_status` | `PredictionService.list_datasets` / `list_models` |

## Invariants enforced in code (not prompts)

- A tool cannot bypass the registry: `ToolRegistry.invoke` is the only path,
  and it validates input against a strict Pydantic model, applies the policy,
  computes input/output checksums and emits a provenance record.
- A run cannot exist without an EGIR session; a terminal EGIR session cannot
  start a new run.
- `evidence.*` tools require a recorded EGIR decision before execution; the
  engine pauses in `awaiting_approval` and resumes only after
  `HarnessService.approve_step` has written a `ResearchDecision`.
- Every tool result is treated as untrusted text when handed back to a model:
  the Deep Agents adapter wraps outputs in `<untrusted_source_data>` and the
  system prompt states the contract.
- Generated sequences, predictions and hypotheses keep their evidence class
  (`EvidenceType.COMPUTATIONAL` / literature assertion); no harness tool can
  relabel them as experimental.
- No secret values are persisted: parameters are redacted with
  `core.security.redact_secrets`, and only env-var names may appear in policy
  metadata.

## Out of scope for this milestone

- Scheduling harness runs on HPC workers (EGIR `hpc_tasks` remains the path).
- Providing a model for Deep Agents: the adapter requires an explicitly
  configured model and returns `not_configured` otherwise (no silent default
  provider, no hidden API call).
- Any scientific claim that the harness improves research outcomes. It is
  execution plumbing; its acceptance criteria are behavioural and tested.
