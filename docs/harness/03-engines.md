# Engines (deterministic, LangGraph, Deep Agents)

All engines execute the *same* `StepMachine` and the same tool registry. The
differences are orchestration and overhead, not scientific semantics.

## `deterministic` (core install)

* Uses `DeterministicPlanner` (derived from EGIR state) unless an operator
  supplies explicit steps.
* Runs steps sequentially, checkpointing after the pass and persisting each
  step as it completes.
* No network beyond the tools themselves; no model.
* Verified by `tests/unit/test_harness_engine.py`,
  `tests/unit/test_harness_service.py`, `tests/integration/test_harness_api_cli.py`.

## `langgraph` (extra: `harness`)

* Builds a `StateGraph` (`plan → execute ⟲ → finalize`) where `execute` calls
  one `StepMachine.run_next()` per visit.
* Compiles with a checkpointer: durable SQLite
  (`<checkpoint_dir>/langgraph/<run_id>.sqlite`) when
  `langgraph-checkpoint-sqlite` is installed, otherwise `InMemorySaver`.
* Resume invokes the same thread; the machine skips completed steps, so a pause
  for approval or a crash continues rather than restarts.
* Verified by `tests/unit/test_harness_langgraph.py` (installed version:
  langgraph 1.3.x; see CI job `harness`).

## `deep_agent` (extra: `deepagents`)

Exploratory mode: a LangChain Deep Agents graph chooses tool calls itself.

* Tools are the harness tools wrapped as `StructuredTool`s (provider-safe
  names: `research_session_overview`), each calling the registry.
* The default Deep Agents toolset (`ls`, `read_file`, `write_file`, `edit_file`,
  `delete`, `glob`, `grep`, `execute`, `task`) is excluded; the backend is an
  in-memory `StateBackend` and all filesystem permissions are denied. No host
  filesystem, no shell, no subagents.
* No default model. Without `ENZYME_X_HARNESS_DEEP_AGENT_MODEL` the engine
  raises `HarnessNotConfigured`; `capabilities()` reports `available=false`
  with the exact reason.
* Approval-gated tools return an `awaiting_approval` payload the model cannot
  bypass. An operator records `approve_step(run_id, "tool.<name>")` and the
  thread can be resumed.
* Verified by `tests/unit/test_harness_deep_agent.py` with a fake chat model:
  the tool list contains only harness tools, an approved-free tool runs and is
  recorded, and a governance tool pauses the run. **Not verified**: any run
  against a real provider (no credentials in this repository), and multi-turn
  planning quality — that is an evaluation question, not a capability claim.

## Choosing an engine

| Need | Engine |
|---|---|
| Reproducible audit/verification of an EGIR session | `deterministic` |
| Same, with graph-runtime checkpointing and LangSmith tracing hooks | `langgraph` |
| Open-ended exploration where a model selects tools | `deep_agent` (configure a model) |

```bash
# deterministic (default)
enzyme-x harness run <session-id>

# LangGraph
enzyme-x harness run <session-id> --engine langgraph

# Deep Agents (requires the extra + a configured model)
ENZYME_X_HARNESS_DEEP_AGENT_MODEL=openai:gpt-5.5 \
  enzyme-x harness run <session-id> --engine deep_agent
```

## Honest limits

* The Deep Agents adapter does not yet map LangChain interrupts onto EGIR
  approvals; approvals are enforced inside the registry instead. Consequence:
  the agent learns about the block from the tool result, not from a runtime
  pause.
* Agent-driven runs do not produce a deterministic plan; `plan.steps` is empty
  and approvals use `tool.<name>` keys.
* Token/LLM budget accounting is EGIR's (`research_max_llm_calls_per_session`);
  the harness counts tool calls and wall-clock/steps only.
