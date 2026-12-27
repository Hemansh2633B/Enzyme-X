# Operating the harness

## Install

```bash
# Core: deterministic engine + every tool that does not need an extra
uv sync --extra dev --extra structure --extra prediction

# Optional orchestration engines
uv sync --extra harness      # LangGraph engine
uv sync --extra deepagents   # Deep Agents engine (also pulls LangGraph)
uv sync --extra mcp          # MCP server surface
```

`uv sync --extra all` deliberately **excludes** `harness`, `deepagents` and
`mcp` so the default environment stays light. Nothing in the core install
imports LangGraph, LangChain, Deep Agents or the MCP SDK.

## CLI

```bash
enzyme-x harness capabilities [--json]     # engines, extras, checkpoint store, tool count
enzyme-x harness tools [--json]            # registry + JSON schema + risk + service
enzyme-x harness run <session-id> \
    [--objective TEXT] [--engine deterministic|langgraph|deep_agent] \
    [--step 'key=tool:{"json": …}' ...] [--include-literature] \
    [--max-steps N] [--max-seconds S] [--actor NAME] [--json]
enzyme-x harness status <run-id> [--json]
enzyme-x harness resume <run-id> [--json]
enzyme-x harness runs [--session ID] [--limit N] [--json]
enzyme-x harness approve <run-id> <step-key> --actor NAME [--rationale TEXT]
enzyme-x harness cancel <run-id> [--reason TEXT]
```

`--step` syntax: `step_key=tool.name:{...}` or `tool.name:{...}` (the step key
defaults to the tool name). Steps run in the order given; repeated step keys are
rejected.

## REST API

Base path `/api/v1/harness`:

| Method & path | Purpose |
|---|---|
| `GET /capabilities` | engines, availability, tool count, checkpoint store |
| `GET /tools` | tool descriptors with schemas |
| `POST /runs` | create a run (body: `session_id`, `objective`, `engine`, `steps`, `policy_overrides`, `iteration_id`, `actor`) |
| `GET /runs?session_id=&limit=` | list runs |
| `GET /runs/{run_id}` | full run view (plan, steps, invocations, checkpoint sequence) |
| `POST /runs/{run_id}/execute` | execute / continue |
| `POST /runs/{run_id}/resume` | resume after approval or interruption |
| `POST /runs/{run_id}/cancel` | cancel |
| `POST /runs/{run_id}/steps/{step_key}/approve` | record an EGIR approval decision |

Errors: `404` unknown run/session, `400` invalid engine/plan/arguments, `409`
illegal state transition, `403` missing approval actor, `501` engine extra not
installed.

The API is protected by the same middleware as the rest of the service
(rate limiting, optional API key, request IDs). Approvals require a non-empty
`actor`; there is no anonymous approval path.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ENZYME_X_HARNESS_ENABLED` | `true` | master switch for harness endpoints |
| `ENZYME_X_HARNESS_DEFAULT_ENGINE` | `deterministic` | engine used when a run does not specify one |
| `ENZYME_X_HARNESS_MAX_STEPS` | `20` | plan-step budget |
| `ENZYME_X_HARNESS_MAX_TOOL_CALLS` | `40` | tool-call budget |
| `ENZYME_X_HARNESS_MAX_SECONDS` | `600` | wall-clock budget |
| `ENZYME_X_HARNESS_MAX_RETRIES_PER_STEP` | `1` | retries per failed step |
| `ENZYME_X_HARNESS_MAX_APPROVALS_PER_RUN` | `25` | approval-request cap |
| `ENZYME_X_HARNESS_ALLOW_NETWORK_TOOLS` | `true` | bounded outbound reads (literature search) |
| `ENZYME_X_HARNESS_CHECKPOINT_DIR` | `<data_dir>/derived/harness/checkpoints` | checkpoint root |
| `ENZYME_X_HARNESS_MAX_CHECKPOINTS_PER_RUN` | `100` | retained checkpoint files |
| `ENZYME_X_HARNESS_DEEP_AGENT_MODEL` | _unset_ | `provider:model` for Deep Agents; unset ⇒ engine unavailable |
| `ENZYME_X_HARNESS_DEEP_AGENT_THREAD_LIMIT` | `24` | max agent turns |
| `ENZYME_X_MCP_SESSION_ID` | _required for MCP_ | EGIR session bound to the MCP server |
| `ENZYME_X_MCP_ALLOW_WRITES` | `false` | expose staged-write tools over MCP |
| `ENZYME_X_MCP_ACTOR` | `mcp_client` | actor recorded by MCP calls |

Secrets are never stored: the Deep Agents model string names a provider/model;
credentials must come from the provider's own environment variables.

## Runbook

**Audit a research session end-to-end**

```bash
enzyme-x research start "Audit PETase evidence for TPA release"   # prints "Session <id> created"
enzyme-x harness run <session-id> --json | tee /tmp/run.json
enzyme-x harness status "$(jq -r .run_id /tmp/run.json)"
```

**Promote a verified claim (two human decisions)**

```bash
enzyme-x harness run <session-id> \
  --step 'verify=research.verify_claim:{"claim_id":"<id>"}' \
  --step 'review=evidence.review_claim:{"claim_id":"<id>","action":"accepted"}' \
  --step 'apply=evidence.apply_claim:{"claim_id":"<id>"}'
enzyme-x harness approve <run-id> review --actor alice --rationale "independent check"
enzyme-x harness resume <run-id>
enzyme-x harness approve <run-id> apply --actor alice --rationale "eligible for experiment"
enzyme-x harness resume <run-id>
enzyme-x harness status <run-id> --json
```

**Triage**

| Symptom | Check |
|---|---|
| run `awaiting_approval` | `steps[].requirements` contains `egir_decision:<step>`; approve with a named actor |
| step `unavailable` | `requirements: ["install_extra:<module>"]` → install that extra |
| step `blocked` | policy denial or governance rule (see `error`) |
| run `budget_exhausted` | raise `--max-steps`/`--max-seconds`; start a new run |
| `501` from API | the requested engine's extra is not installed (`capabilities` says which) |
| `409` | the run is terminal or not awaiting approval |

## Observability

* Every run emits EGIR events (`harness_run_created`, `harness_run_state_changed`,
  `harness_gaps_detected`, `harness_step_approved`, `harness_run_finished`) into
  `research_events`; read them with `enzyme-x research status <session-id>` or
  `enzyme-x research report <session-id>`.
* `harness_tool_invocations` records service path, versions, parameters,
  input/output checksums and duration for each call.
* LangGraph runs can be traced with LangSmith by setting the standard
  `LANGSMITH_*` environment variables; the harness itself adds no tracing.

## Testing

```bash
pytest tests/unit/test_harness_*.py tests/integration/test_harness_api_cli.py -q
```

Without the optional extras the engine-specific tests skip (they assert the
skip is reported, not that the feature is silently absent). CI runs the whole
harness suite twice: core-only in the main job, and with `--extra harness
--extra deepagents --extra mcp` in the `harness` job.
