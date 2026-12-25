# Enzyme-X Architecture (Phase 7 review)

Enzyme-X is a **modular monolith**: one Python package (`enzyme_x`), one
relational database (SQLite local / PostgreSQL shared), one FastAPI app, one
CLI, and a static React frontend. No microservices.

## Layers and boundaries

| Layer | Modules | Rule |
|---|---|---|
| Configuration | `config.py` (`Settings`, env-prefixed) | Single settings object; no ad-hoc env reads elsewhere. |
| Core domain | `core/` (exceptions, enums, identifiers, security helpers) | No DB/FastAPI imports. |
| Database | `database/` (models, repositories, session, migrations, integrity, backup) | Repositories are the only SQL gateway; services never hand-roll queries against foreign tables. |
| Scientific services | `sources/`, `services/`, `protein_intelligence/`, `prediction/`, `research/`, `research_agents/`, `knowledge_graph/`, `active_learning/`, `evidence_integration/`, `reproducibility/` | Depend on repositories + core; never on FastAPI request objects. |
| Interface | `api/` (routes, schemas, security middleware), `cli/` (Typer) | Thin adapters: validate → call service → serialise. No business logic. |
| Frontend | `frontend/` (React+TS+Vite) | Talks only to `/api/v1`; stores no scientific state. |

## Cross-cutting concerns

- **Errors:** `EnzymeXError` hierarchy (`core/exceptions.py`); API maps to
  HTTP status codes centrally; CLI converts to clean failures.
- **Transactions:** session-per-operation via repositories; critical writes
  (promotion, append-only model registry) never partially commit.
- **Versioning:** single authoritative version in `pyproject.toml`
  (metadata-first at runtime; consistency test enforces frontend parity).
- **Background work:** research sessions and training runs persist state in
  the DB and are resumable; there is no external broker by design.

## Known coupling hotspots (accepted, documented)

- `prediction/service.py` orchestrates data/splits/features/models/uncertainty
  — large but cohesive; decomposition is tracked as future work, not rushed.
- `api/routes.py` and `cli/main.py` are large adapter modules; new endpoints
  should delegate immediately to services.
