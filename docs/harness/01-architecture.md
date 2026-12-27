# Harness architecture

## Layers and ownership

```
                 ┌─────────────────────────────────────────────────┐
   interfaces    │ CLI (`enzyme-x harness …`) · REST `/api/v1/harness` · MCP │
                 └───────────────┬─────────────────────────────────┘
                                 │  (thin adapters, same objects)
                 ┌───────────────▼─────────────────────────────────┐
   orchestration │ HarnessService (runs, approvals, persistence)    │
                 │  ├ DeterministicEngine  (core)                   │
                 │  ├ LangGraphEngine      (extra: harness)         │
                 │  └ DeepAgentEngine      (extra: deepagents)      │
                 │ StepMachine: gate → invoke → provenance → budget │
                 │ Checkpoints: filesystem JSON (+ LangGraph sqlite)│
                 └───────────────┬─────────────────────────────────┘
                                 │  typed tools only
                 ┌───────────────▼─────────────────────────────────┐
   science (EGIR)│ ResearchOrchestrator · gaps · planning · retrieval│
                 │ verification · governance · scoring · prediction │
                 │ Protein Intelligence (read-only)                 │
                 └───────────────┬─────────────────────────────────┘
                                 │
                 ┌───────────────▼─────────────────────────────────┐
   data          │ Phase 1–4 tables + harness_runs/steps/invocations│
                 └─────────────────────────────────────────────────┘
```

EGIR owns science, budgets, provenance, validation, governance and approvals.
The harness owns *execution*: which tool runs next, whether policy permits it,
what it produced, and how to resume after a crash. Agents cannot reach the
database except through registered tools.

## Data model

| Table | Purpose | Bound to EGIR by |
|---|---|---|
| `harness_runs` | objective, engine, state, policy, budgets, plan, pending step, summary, checkpoint sequence | non-null FK `session_id → research_sessions`; optional FK `iteration_id → research_iterations` |
| `harness_steps` | one row per plan step (`unique(run_id, step_key)`) with status, attempts, gate, provenance JSON, approval decision id | FK `run_id` |
| `harness_tool_invocations` | one row per tool execution: service, service/tool version, parameters, input/output checksums, evidence class, duration, error | FK `run_id`, optional FK `step_id` |

Nothing scientific is stored here. Verified claims, experiments, datasets and
models are written by the services the tools call, in the tables those services
already own.

## Run lifecycle

```
created → planning → executing → completed
                             ↘ completed_with_limitations
                             ↘ failed
                             ↘ awaiting_approval → (EGIR decision) → executing/…
                             ↘ budget_exhausted (terminal for this run)
                             ↘ cancelled
```

Every transition also writes an EGIR `research_events` row
(`harness_run_created`, `harness_run_state_changed`, `harness_gaps_detected`,
`harness_step_approved`, `harness_run_finished`, …), so an auditor who only
reads the EGIR event stream still sees what the harness did.

## Invariants

1. **No scientific operation is re-implemented.** Each `ToolSpec.service` names
   a real Enzyme-X callable; `tests/unit/test_harness_tools.py` resolves all of
   them.
2. **No run without a session.** `HarnessService.create_run` refuses an unknown
   or terminal EGIR session (HTTP 404/409, CLI exit 1).
3. **No self-approval.** Governance and expensive-compute tools are gated; the
   gate opens only when a `research_decisions` row with
   `decision_type="harness_step_approval"` exists for that step.
4. **No silent promotion.** `evidence.apply_claim` still calls
   `governance.apply_claim`, which requires `approved` status plus
   `eligible_for_experiment`.
5. **No secrets in records.** Parameters are sanitised with
   `core.security.redact_secrets`; error text is redacted and bounded.
6. **Untrusted data stays untrusted.** Tool output handed to a model is wrapped
   in `<untrusted_source_data>` and the system prompt forbids following it.
7. **Optional dependencies stay optional.** The deterministic engine and all
   tools except `prediction.*` run on the core install; LangGraph/Deep Agents/
   MCP are extras and are reported honestly by `capabilities()`.

## What the harness deliberately does not do

* It does not plan science. `DeterministicPlanner` derives steps from EGIR
  state (gaps, pending claims, planned queries); it invents nothing.
* It does not hold a model by default. Deep Agents requires
  `ENZYME_X_HARNESS_DEEP_AGENT_MODEL`.
* It does not submit HPC jobs (`research/hpc_tasks.py` owns that) and does not
  promote champions (`research/governance.py` owns that).
