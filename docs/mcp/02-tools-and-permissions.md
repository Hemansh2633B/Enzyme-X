# 02 — Tools and permissions

## Metadata every tool carries

| Field | Meaning | Why it matters |
|---|---|---|
| `name` / `tool_version` | `<server>.<verb>` and a version | audit and drift detection |
| `description` | what it does, not what it might do | the model reads this; honesty is a security control |
| `input_model` | strict pydantic model (`extra="forbid"`) | malformed arguments never reach science code |
| `output_model` | declared content schema | the client can validate what it receives |
| `service` | dotted path of the canonical implementation | one implementation, checked by `doctor` |
| `permission` | `read` \| `write` \| `compute` \| `network` | decides grants, scopes, authentication |
| `harness_risk` | `ToolRisk` from the H1 policy engine | chooses the gate decision |
| `intensity` | `light` \| `moderate` \| `heavy` | capacity planning and future scheduling |
| `timeout_seconds` | per-call ceiling (also capped globally) | bounded latency |
| `data_classification` | `public` \| `internal` \| `sensitive` \| `restricted` | disclosure control |
| `provenance` | `none` \| `reference` \| `checksum` \| `full` | what a caller may rely on |
| `approval_required` | bool | writes/submissions that need an EGIR decision |
| `allowed_roles` | subset of `supervisor`, `worker`, `critic` | per-agent allowlists |

## Tool catalogue (Milestone 2)

| Tool | Permission | Risk | Roles | Service |
|---|---|---|---|---|
| `literature.search` | read | read_only | all | `services.literature_search` |
| `literature.get` | read | read_only | all | `services.literature_get` |
| `protein.list` | read | read_only | all | `services.protein_list` |
| `protein.profile` | read | read_only | all | `services.protein_profile` |
| `protein.experiments` | read | read_only | all | `services.protein_experiments` |
| `ml.dataset_versions` | read | read_only | all | `services.dataset_versions` |
| `models.runs` | read | read_only | all | `services.model_runs` |
| `hpc.jobs` | read | read_only | all | `services.hpc_jobs` |
| `hpc.job_status` | read | read_only | all | `services.hpc_job_status` |
| `evidence.session_summary` | read | read_only | all | `services.session_summary` |
| `evidence.run_bundle` | read | read_only | all | `services.run_bundle` |
| `web.fetch_metadata` | network | read_only | all | `services.web_metadata` (only when `ENZYME_X_MCP_NETWORK_ENABLED=true`) |

Writes and compute are not shipped in this milestone. The authorisation path for
them exists and is tested with synthetic specs.

## Authorisation rules

1. **Role.** The caller's role must be listed on the exposure. `worker` and
   `critic` are read-only everywhere; `supervisor` is required for anything
   non-read.
2. **Grant.** A non-read call also needs `tool:<name>` in the caller's grants (or
   the `mcp:write` scope) plus `mcp:network` for network calls. A configured
   external server is never trusted wholesale either.
3. **Authentication.** Writes, compute and network calls require
   `authenticated=True` (only the HTTP transport can produce that; a stdio
   session never can).
4. **Policy engine.** The exposure's `harness_risk` is passed to
   `HarnessPolicy.decide`. Under the default policy:
   * `read_only`, `staged_write` → allowed (given 1–3),
   * `expensive_compute`, `external_submission`, `governance_gated`,
     `destructive` → **approval required**, which MCP cannot grant — the caller
     must use the CLI/API where an actor and an EGIR decision are recorded.

Denials are results (`status="denied"` or `"approval_required"`) with a reason,
and they are audited. Nothing is silently skipped.

## Adding a tool

1. Implement (or reuse) the canonical service function. It takes
   `(args: BaseModel, ctx: McpCallContext)` and returns a dict.
2. Add a strict argument model and a declared output model.
3. Register an `McpToolSpec` in the owning `servers/<domain>.py` with all
   metadata — no defaults silently deciding permission class or roles.
4. `enzyme-x mcp doctor` must show `service_bindings: ok`.
5. Extend `tests/unit/test_mcp_registry.py` expectations and add a transport test
   if the tool has interesting failure modes.

Never: query the database from a server module, catch `Exception` to "keep
going", accept unstructured `**kwargs` as the public schema, or expose a write
without `approval_required=True` and a policy risk in the approval set.
