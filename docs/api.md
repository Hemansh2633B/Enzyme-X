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

The operations endpoints are read-only and degrade to stated reasons: an
uninitialised database, a missing run or an unreadable audit log is reported in
the payload (with the command that fixes it) rather than raised as a 500.

The API is read-focused in Phase 1 (plus evidence review). It never exposes
arbitrary queries; database access goes through repositories/services with
session dependency injection (`enzyme_x.api.dependencies`).
