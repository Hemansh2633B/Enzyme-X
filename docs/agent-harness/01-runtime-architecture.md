# Agent harness — runtime architecture (Milestone 1)

Status: implemented foundation. Package: `src/enzyme_x/agent_harness/`.
Related: `docs/harness/` (Milestone H1 tool-execution harness). They are
deliberately separate: the **agent harness runs agents**, the **H1 harness runs
tools**.

## Problem

EGIR (Phase 4) already executes research deterministically: `ResearchOrchestrator`
owns sessions, iterations, tasks, budgets, gap detection, planning, retrieval,
verification, governance and provenance; `AgentRunner` + `ProviderRegistry` own
single-shot, schema-validated LLM calls with `AgentExecution` records.

What is missing is a **long-running agent runtime**: a supervisor that
decomposes a research task, specialist workers, an independent critic, and an
execution substrate that can be checkpointed, resumed after a crash, bounded by
wall-clock/token/cost/tool/depth budgets, cancelled, and observed — without
becoming a second source of scientific truth or a place where secrets leak.

## Decisions

1. **Optional package, core-safe import.** `enzyme_x.agent_harness` imports no
   LangGraph, LangChain, Deep Agents, provider SDK or OpenTelemetry module at
   import time. Every SDK touch is inside a function. The core install imports
   and runs with none of them (`tests/unit/test_agent_harness_isolation.py`
   proves it in a subprocess with a meta-path blocker).
2. **SDK behind protocols.** `AgentAdapter` (invoke/stream/resume), `ChatModel`
   (invoke/stream), `CheckpointStore` (saver/latest/list) are Protocols. Deep
   Agents + LangGraph live in one adapter (`DeepAgentsAdapter`) and one
   checkpointer wrapper. A future SDK version changes those two files only.
3. **Roles are configuration, not code.** `supervisor` (high-reasoning),
   `worker` (cost-effective), `critic` (independent provider/model) map to
   provider + model *aliases*. No model id is hardcoded in Python; aliases are
   resolved from settings (`ENZYME_X_AGENT_HARNESS_MODELS` /
   `..._PROVIDERS`). An alias is a configuration label — the harness never
   claims the provider actually hosts that model.
4. **Capabilities are declared or unknown — never assumed.** A `CapabilitySet`
   has tri-state fields (`True`/`False`/`None`). Routing treats `None` as
   "cannot satisfy a requirement" and records why.
5. **Execution state is not science.** Run metadata lives in
   `agent_harness_tasks` (FK-bound to `research_sessions`/`research_iterations`/
   `research_tasks`) plus checkpoint files/SQLite under the derived data
   directory. No claims, experiments, evidence classifications or model
   registry state are written by the harness. Agents return *proposals*; EGIR
   services remain the only writers of scientific records.
6. **Async-free, deadline-enforced runtime.** The Foundation is synchronous
   (`AgentRunner` is synchronous), so the runtime uses a bounded thread pool,
   cooperative `CancelToken`s and hard deadlines instead of asyncio. A blocked
   provider thread can outlive its deadline; this is documented, not hidden.

## Components

```
factory.create_harness(config, dependencies)
   │
   ├── HarnessConfig (pydantic, validated without network I/O)
   ├── ProviderRegistry  (alias → ProviderSpec → ChatModel builder)
   ├── ModelRouter       (capability + policy + budget → RouteDecision)
   ├── CheckpointStore   (memory | sqlite; thread ↔ EGIR identity)
   ├── Telemetry         (events, redaction, optional OpenTelemetry)
   └── AgentHarnessRuntime
           ├── AgentAdapter  (fake | deep_agents)
           ├── TaskRepository (agent_harness_tasks rows + ledger sidecars)
           └── budgets / deadlines / retries / cancellation / depth
```

### Identity

```
thread_id  = "egir:<session_id>:<iteration_id|->:<task_id>"
task_id    = agent-harness UUID (authoritative EGIR ids stay untouched)
```

`thread_id` carries the EGIR context so a checkpoint can always be traced back
to its session/iteration/task; `decode_thread_id` refuses ids that do not match
the schema, and `run_task` refuses a request whose `session_id` disagrees with
the thread it resumes.

### Task lifecycle

```
pending → running → completed | failed | cancelled | timed_out | budget_exhausted
                 ↘ paused (checkpointed, resumable)
```

Every transition writes a structured event and a ledger entry; the row is
updated in the same transaction. `resume_task` accepts `paused`, `failed`,
`timed_out` and `budget_exhausted` (with a fresh budget) — never a completed or
cancelled task.

### Budgets and limits

| Limit | Enforced where |
|---|---|
| `max_workers` | `threading.BoundedSemaphore` around adapter execution |
| task/session wall clock | deadline checks before/after each adapter step + `future.result(timeout)` |
| `max_model_calls`, `max_tokens`, `max_cost_usd` | `UsageMeter`, re-checked before every model call |
| `max_tool_calls` | `UsageMeter.record_tool_call` (adapters report tool use) |
| `max_delegation_depth` | request validation (walks the parent chain) |
| retries | bounded exponential backoff with jitter, capped delay |
| context/artifact size | `context.py` truncation with explicit `truncated` markers |

### Secrets

Provider specs carry **env-var names** only (`api_key_env`), never values. All
payloads pass `harness.serialization.sanitize_payload` (key-based + value-based
redaction) before being persisted, logged or traced; free text additionally goes
through `core.security.redact_secrets` (Bearer tokens, `Authorization:` headers,
`api_key=`-style pairs). Telemetry attributes are limited to an allowlist.

### Failure honesty

Missing extras, unconfigured providers, unknown capabilities and budget
exhaustion are explicit states (`HarnessDependencyMissing`,
`HarnessNotConfigured`, `RoutingError`, `BudgetExceeded`, …), surfaced in
`get_task_status`. Nothing is retried silently, no model is invented and no
result is fabricated.

## Relationship to existing components

| Existing | Used by the harness as |
|---|---|
| `ResearchSession/Iteration/Task` | immutable identity + FK targets; never mutated by the harness |
| `ProviderRegistry`, `AgentRunner` | preserved untouched (single-shot, schema-validated calls) |
| `model_zoo.ModelCard` | capability/context/cost inputs to routing (read-only) |
| `Settings` | new `agent_harness_*` fields, same env prefix |
| `core.security` / `harness.serialization` | redaction and canonical JSON |
| H1 `harness` tools | **out of scope this milestone** (no tools, no MCP) |

## Test map

| Requirement | Test |
|---|---|
| core installs/imports without agent SDKs | `tests/unit/test_agent_harness_isolation.py` (subprocess + meta-path blocker) |
| roles/aliases from settings, no hardcoded ids | `tests/unit/test_agent_harness_config_routing.py::test_from_settings_parses_json_configuration` |
| capability-unknown never satisfies a requirement | `test_unknown_capability_never_satisfies_a_requirement` |
| availability/policy/budget routing | `test_fake_models_are_rejected_unless_policy_allows_them`, `test_budget_is_considered_before_routing`, `test_cost_ceiling_rejects_unknown_cost_models` |
| budgets (calls/tokens/cost/tools) | `tests/unit/test_agent_harness_runtime.py::test_*_budget_is_enforced` |
| deadline, cancellation, retries, depth, worker cap | same file (`test_deadline_*`, `test_cancellation_*`, `test_retry_*`, `test_delegation_depth_*`, `test_concurrency_*`) |
| thread ↔ EGIR identity, restart/resume, durable saver | `tests/unit/test_agent_harness_checkpoints.py` |
| secrets absent from rows/events/checkpoints/errors | `tests/unit/test_agent_harness_secrets.py` |
| Deep Agents adapter with fake model | `tests/unit/test_agent_harness_deep_agents.py` |
| EGIR deterministic workflow unaffected | full `pytest -q` suite (608+ passed) |

## Verified vs unverified

* Verified offline: import isolation, config validation, routing decisions,
  budget/deadline/cancellation/retry/depth enforcement, checkpoint identity and
  restart/resume with the fake adapter and with SQLite, secret redaction, Deep
  Agents adapter with a fake `BaseChatModel`.
* Unverified: any live provider call (no credentials were used and no network
  request is made), provider capability claims (declared by configuration only),
  cross-process resume correctness under concurrent writers, OpenTelemetry export
  to a real collector (`opentelemetry-sdk` is not installed here), and Deep
  Agents pause/interrupt semantics (the runtime never interrupts a graph thread;
  approvals are Milestone H1's job).
* Deliberately out of scope: tools, MCP and specialist sub-agents.
