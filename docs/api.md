# API

Start with `enzyme-x serve` or `uvicorn enzyme_x.api.main:app`.
Interactive OpenAPI docs: `/docs`. All business endpoints are versioned
under `/api/v1`, return validated Pydantic schemas, and support
`limit` (1–500) / `offset` pagination via `PageOut {total, limit, offset, items}`.

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness + database reachability (also at `/api/v1/health`) |
| `GET /api/v1/sources` | Known data sources |
| `GET /api/v1/sources/status` | Source retrieval status (last success/failure) |
| `GET /api/v1/proteins` | List proteins; filters: `substrate`, `organism`, `verified`, `has_sequence`, `q`, `uniprot_accession` |
| `GET /api/v1/proteins/{id}` | Protein by internal id, UniProt accession, or source id (incl. sequence, organism, annotations, publication ids) |
| `GET /api/v1/organisms` | List organisms |
| `GET /api/v1/substrates` | List substrates |
| `GET /api/v1/publications` | List publications; filters: `q`, `year`, `protein_id` |
| `GET /api/v1/publications/{id}` | Publication by internal id, DOI, PMID, or PMCID |
| `GET /api/v1/experiments` | List experimental measurements; filters: `protein_id`, `substrate`, `endpoint` |
| `GET /api/v1/experiments/{id}` | One experiment |
| `GET /api/v1/evidence` | List evidence claims; filters: `protein_id`, `review_status`, `evidence_type`, `claim_type` |
| `GET /api/v1/evidence/{claim_id}` | One claim |
| `POST /api/v1/evidence/{claim_id}/review` | Human review: `{"status": "accepted|rejected|requires_clarification", "note": "..."}` |
| `GET /api/v1/ingestion-runs` | Ingestion run traces |
| `GET /api/v1/datasets` | Imported versioned datasets (PAZy assays) |
| `GET /api/v1/operations/summary` | Operations board: product facts, computed readiness checklist, evaluation progress (suite, latest run, trend, regression gate, task detail, review queue), policy posture, database snapshot. `history_limit` 1–50, default 12 |
| `GET /api/v1/operations/evaluation` | The evaluation section of the board alone; same payload shape as `summary.evaluation` |
| `GET /api/v1/harness/health` | Harness readiness: database, engines, checkpoints, policy, providers, MCP — each check carries a `remediation` |
| `GET /api/v1/harness/models` | Provider/role routing; credentials as environment-variable **names** and presence booleans |
| `GET /api/v1/harness/requirements` | Which optional harness extras are actually installed |
| `GET /api/v1/harness/capabilities` | Engines, tools, checkpoint store, policy summary |
| `GET /api/v1/harness/tools` | Tool descriptors: risk, evidence class, requirements |
| `GET /api/v1/harness/runs` | Recent runs; filters `session_id`, `state`, `limit` |
| `POST /api/v1/harness/runs` | Create a run (registered tools only, validated against policy) |
| `GET /api/v1/harness/runs/{id}` | One run: plan, steps, invocations, budget |
| `GET /api/v1/harness/runs/{id}/events` | Persisted event timeline + step and tool-call view |
| `POST /api/v1/harness/runs/{id}/execute` · `/resume` · `/pause` · `/cancel` | Lifecycle; `409` on a terminal run, `403` on a policy refusal |
| `GET /api/v1/harness/runs/{id}/report` | Reproducible Markdown report (`?download=true` for an attachment) |
| `GET /api/v1/harness/runs/{id}/artifacts` | Artefact metadata: name, bytes, SHA-256, `downloadable` |
| `GET /api/v1/harness/runs/{id}/artifacts/{name}` | Download (path-confined to the data directory, 64 MiB cap) |
| `GET /api/v1/harness/approvals` | Steps genuinely awaiting a human decision |
| `POST /api/v1/harness/approvals/{run_id}/{step_key}` | `{"actor", "decision": "approve"\|"reject", "rationale"}`; an empty `actor` is a `422` |
| `GET /api/v1/harness/mcp/servers` | Registered MCP servers, transports, tool counts — never secrets |

The operations endpoints are read-only and degrade to stated reasons: an
uninitialised database, a missing run or an unreadable audit log is reported in
the payload (with the command that fixes it) rather than raised as a 500.

The harness endpoints read the database and the checkpoint/artefact store, so a run survives a
restart. `GET /metrics` also exports harness counters
(`enzyme_x_harness_runs{state=…}`, `enzyme_x_harness_tool_calls_total`,
`enzyme_x_harness_approvals_pending`, `enzyme_x_harness_ready`) — counts only, no objective, arguments
or paper text. See `docs/harness/07-production-surface.md`.

The API is read-focused in Phase 1 (plus evidence review). It never exposes
arbitrary queries; database access goes through repositories/services with
session dependency injection (`enzyme_x.api.dependencies`).
