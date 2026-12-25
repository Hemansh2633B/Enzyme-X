# Architecture

Enzyme-X Phase 1 is a layered Python package (`src/enzyme_x`). Layers depend
only "inwards": source adapters know nothing about the database; services
know nothing about HTTP; the CLI and API are thin presentation layers over
services.

```
CLI (Typer) ─┐
API (FastAPI)├─► Services ─► Repositories ─► SQLAlchemy models ─► SQLite/Postgres
             │        │
Research ────┘        └─► IngestionService (idempotent upserts + provenance)
Coordinator                ▲
   │                       │ normalized records (Pydantic)
   ├─► PAZyAdapter ────────┤
   ├─► UniProtAdapter ─────┤   (httpx, retries/backoff, ETag cache)
   └─► EuropePMCAdapter ───┘
Extraction: DeterministicExtractor | LLMExtractor (optional) ─► EvidenceClaimRecord
Datasets: PAZy assay importer · CSV/JSON exporters · validation
```

## Package map

| Package | Responsibility |
|---|---|
| `enzyme_x.config` / `logging` | Environment settings (`.env`), structured logging |
| `enzyme_x.core` | Enums (evidence/review/material), exceptions, identifier normalization + checksums, normalized record schemas |
| `enzyme_x.sources` | HTTP client with retry/cache; PAZy, UniProt, Europe PMC adapters |
| `enzyme_x.database` | SQLAlchemy models, session factories, repositories, Alembic migrations |
| `enzyme_x.services` | Idempotent ingestion (upserts, conflicts, provenance), protein/publication queries |
| `enzyme_x.extraction` | Deterministic + optional LLM extractors, claim schemas/dedup |
| `enzyme_x.research` | Query expansion, publication matching, `ResearchCoordinator` |
| `enzyme_x.datasets` | PAZy assay importer, exporters, validation |
| `enzyme_x.api` | FastAPI app factory, dependency injection, versioned routes |
| `enzyme_x.cli` | Typer CLI (`enzyme-x`) |

## Key design decisions

* **Adapters never touch the DB.** They return normalized Pydantic records
  plus the raw payload; the ingestion service owns all writes, so sources
  can be swapped or mocked independently.
* **Strong-identifier matching only.** Proteins merge by source+source-id,
  UniProt accession, or sequence MD5 — never by name similarity. Publications
  merge by DOI → PMID → PMCID → source id.
* **Conflicts are data.** Divergent incoming values create
  `annotation_conflicts` rows; stored values are never silently overwritten.
* **Provenance is a table, not a log line.** Every entity links to
  `data_provenance` rows (source, record id, URL, retrieval time,
  transformation version, dataset version, content SHA-256, raw payload),
  deduplicated by checksum so re-ingestion is a no-op.
* **Graceful degradation.** Each source failure is recorded on the
  `data_sources`/`ingestion_runs` tables and in the research summary; other
  sources' stored data stays queryable.
* **PostgreSQL-ready.** Models use portable types (`JSON`) and standard
  constraints; switching databases is a URL change (`ENZYME_X_DATABASE_URL`).

## Determinism

Search-term expansion, publication matching, evidence extraction, dedup
keys, and content checksums are all deterministic pure functions, which is
what makes the offline test suite (and reproducible research runs) possible.
