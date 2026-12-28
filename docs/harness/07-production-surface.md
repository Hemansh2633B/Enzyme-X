# Harness — Production surface (Milestone 13)

Milestone H1 built the governed execution harness (tools, policy, checkpoints). This milestone
makes it *operable*: one CLI vocabulary, one versioned API, one dashboard area, health and metrics,
and deployment profiles that state what they install.

The design rule is unchanged from H1: **the harness executes tools; it does not create scientific
state on its own.** Every write goes through EGIR governance, and every approval names a human.

## CLI

The canonical namespace stays `enzyme-x harness …` (it already existed in H1). We did not add a
second `enzyme-x agents harness …` prefix: two spellings of the same command would drift, and the
project's rule is one vocabulary per capability.

| Requested spelling | What you actually run | Why |
|---|---|---|
| `agents harness doctor` | `enzyme-x harness doctor` | deployment readiness, one JSON payload |
| `agents harness models` | `enzyme-x harness models` | providers/routes, env-var **names** only |
| `agents harness tools` | `enzyme-x harness tools` | tool descriptors with risk/evidence class |
| `agents harness mcp list` | `enzyme-x mcp list` (or `enzyme-x harness mcp`) | MCP is its own subsystem since Milestone 2 |
| `agents harness mcp serve` | `enzyme-x mcp serve` | transports and auth live in `docs/mcp/04-transports-and-auth.md` |
| `agents harness run <objective>` | `enzyme-x harness run <session-id> --objective …` | a run always belongs to an existing EGIR session |
| `agents harness status <id>` | `enzyme-x harness status <run-id>` | state, steps, provenance |
| `agents harness resume <id>` | `enzyme-x harness resume <run-id>` | replays the checkpoint, skips completed steps |
| `agents harness pause <id>` | `enzyme-x harness pause <run-id> --reason …` | new in this milestone |
| `agents harness cancel <id>` | `enzyme-x harness cancel <run-id> --reason …` | terminal, recorded |
| `agents harness approve <proposal-id>` | `enzyme-x harness approve <run-id> <step-key> --actor <name>` | an approval names the run, the step and the human |
| `agents harness report <session-id>` | `enzyme-x harness report <run-id> --out file.md` | a report belongs to a run, not to a session |
| `agents harness eval run` | `enzyme-x eval run --system deterministic-baseline` | the evaluation programme is its own surface (Milestone 12) |

New in this milestone: `doctor`, `models`, `events`, `pause`, `reject`, `approvals`, `report`,
`artifacts`, `mcp`, `demo`, and the terminal board `tui`
([13-terminal-board.md](13-terminal-board.md)).

```bash
enzyme-x harness doctor           # is this deployment able to run anything?
enzyme-x harness models           # which provider env vars are set (names only)
enzyme-x harness demo             # offline: EGIR session → 3 read-only tools → report
enzyme-x harness run <session>    # governed run over an existing EGIR session
enzyme-x harness status <run>
enzyme-x harness events <run>     # persisted timeline: events, steps, tool calls
enzyme-x harness pause <run> --reason "waiting on a curator"
enzyme-x harness resume <run>
enzyme-x harness approvals        # what a human owes the system
enzyme-x harness approve <run> <step> --actor alice --rationale "..."
enzyme-x harness reject  <run> <step> --actor alice --rationale "..."
enzyme-x harness report  <run> --out report.md
enzyme-x harness artifacts <run>
enzyme-x harness mcp
enzyme-x harness tui              # live board; --once for a single frame
```

## API (versioned, read-mostly)

All endpoints are under `/api/v1/harness`. Reads are safe for the `reader` role; the two mutations
(`pause`, decision) name their actor and are recorded as EGIR events/decisions.

| Endpoint | Purpose |
|---|---|
| `GET /harness/capabilities` | engines, tools, checkpoint store, policy (H1) |
| `GET /harness/tools` | tool descriptors (H1) |
| `GET /harness/health` | readiness: engines, checkpoints, policy, MCP, providers — each with a remediation |
| `GET /harness/models` | provider and role routing; environment-variable **names** only |
| `GET /harness/requirements` | which optional packages are actually installed |
| `GET /harness/runs` | recent runs (`session_id`, `state`, `limit`) |
| `POST /harness/runs` | create a run (registered tools only, validated against policy) |
| `GET /harness/runs/{id}` | one run: plan, steps, invocations |
| `GET /harness/runs/{id}/events` | persisted event stream + step and tool-call view |
| `POST /harness/runs/{id}/execute` · `/resume` · `/pause` · `/cancel` | lifecycle |
| `GET /harness/runs/{id}/report` | reproducible Markdown (`?download=true` for an attachment) |
| `GET /harness/runs/{id}/artifacts` | artefact metadata (name, bytes, SHA-256, downloadable) |
| `GET /harness/runs/{id}/artifacts/{name}` | download, path resolved **under the data directory** |
| `GET /harness/approvals` | the queue: run, step, tool, risk, requirements |
| `POST /harness/approvals/{run}/{step}` | `{"actor", "decision": "approve"\|"reject", "rationale"}` |
| `GET /harness/mcp/servers` | registered servers, transports, tool counts (no secrets) |

Error mapping is unchanged: `404` unknown run/step, `409` wrong state (terminal run, already
executed), `403` policy refusal, `400` invalid request, `501` optional dependency missing.

Artefact downloads are bounded (64 MiB over HTTP) and confined: an artefact whose location is
outside `ENZYME_X_DATA_DIR` is listed as `downloadable: false` and never served.

## Dashboard: Research Harness

`frontend/src/Harness.tsx` (tab “Research Harness”) renders exactly the endpoints above:

- deployment readiness strip and per-check table with remediations;
- model routes — provider names and env-var names, with an explicit “offline / deterministic” badge;
- the approval queue with **approve / reject** buttons; the actor is typed into the header and sent
  with every decision;
- run list, EGIR session state, plan/assignments, per-step status and attempts;
- tool calls with status, gate, duration, evidence label and output checksum;
- the persisted event timeline, checkpoints and resumability;
- artefact metadata with checksums and downloads;
- the rendered run report;
- MCP servers, and the HPC job list read from the existing `/hpc/jobs` endpoint.

**Provenance labels.** Every tool call and evidence row carries one of: *experimental evidence*,
*literature claim*, *computational prediction*, *hypothesis*, *unclassified*. The legend states what
each means and that a completed step means “the tool ran”, not “the answer is correct”. Token/cost
usage is shown only when the engine meters it; the deterministic engine says **not metered** rather
than showing a zero.

## Observability

- `GET /health/live`, `/health/ready`, `/health/dependencies` (existing probes; readiness performs a
  database round-trip).
- `GET /metrics` now also exports harness counters read from the database:
  `enzyme_x_harness_runs{state=…}`, `enzyme_x_harness_tool_calls_total`,
  `enzyme_x_harness_approvals_pending`, `enzyme_x_harness_ready`. Counts only — no objective, no
  tool arguments, no paper text.
- Structured request logs carry `X-Request-ID` and status/latency; no request body is logged.
- Every run persists an event timeline (`harness_run_created`, `harness_run_state_changed`,
  `harness_run_paused`, `harness_step_approved`, `harness_step_rejected`, `harness_run_cancelled`,
  `harness_run_finished`) that survives restarts.
- Telemetry mode is `events` by default. Anything that would ship content to an external collector
  is **off by default**; see `docs/harness/08-deployment-profiles.md` § “What never leaves the
  deployment”.

## Related documents

- `docs/harness/01-architecture.md` — engine/tool/policy design (H1)
- `docs/harness/02-tools-and-policy.md` — tool risks and gates
- `docs/harness/04-checkpoints-and-resume.md` — checkpoint semantics
- `docs/harness/08-deployment-profiles.md` — profiles, environment variables, TLS, backups
- `docs/harness/09-operations-runbook.md` — day-two operations
- `docs/harness/10-tool-and-mcp-catalogue.md` — generated catalogue
- `docs/harness/11-unsupported-and-unverified.md` — what this milestone does **not** claim
