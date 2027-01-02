# Development

## Setup

```bash
uv sync --extra dev
cp .env.example .env   # optional; tests use tmp dirs automatically
```

## Quality gates (mirrors CI)

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/enzyme_x
uv run pytest -q
uv run pytest --cov=src/enzyme_x --cov-report=term-missing
uv run python scripts/demo_offline.py   # offline end-to-end demo
```

CI (`.github/workflows/ci.yml`) runs the quality gates and offline tests on
Python 3.11 and 3.12, plus an Alembic `upgrade head` check against an empty
database. Python 3.13 is not currently claimed: the locked dependency set needs
a separate compatibility review and refresh before another interpreter job is
added.

## Tests

- `tests/unit/` — identifiers, schemas, adapters (respx-mocked HTTP),
  extraction (deterministic + mocked LLM), validation, exporters.
- `tests/integration/` — idempotent ingestion, assay import, full offline
  research workflow (PAZy → UniProt → Europe PMC → evidence → export →
  re-ingest with zero duplicates), API endpoints, CLI commands, migrations.
- Fixtures in `tests/fixtures/` are transcribed from the real PAZy /
  UniProt / Europe PMC response schemas. Live-network tests must be marked
  `@pytest.mark.network` and are excluded from default runs.

Coverage target: ≥80% for core business logic and source normalization. CI
publishes an XML coverage report; use the report from the current run rather
than relying on a hard-coded percentage in this guide.

## Making changes

1. Add/extend tests first for behavioral changes.
2. Keep adapters DB-free; put writes in `IngestionService`; keep
   classification/provenance rules explicit.
3. Schema changes: edit models, then
   `uv run alembic revision --autogenerate -m "describe change"` and verify
   `alembic upgrade head` from an empty database.
4. Run ruff format + check, mypy, and the full test suite before pushing.

## Conventions

- Type hints throughout; Pydantic v2 schemas in `core/schemas.py` are the
  normalized interchange format.
- Scientific-integrity rules in `docs/scientific-evidence.md` are
  non-negotiable (no fabricated data, no silent overwrites/conversions).
- `data/`, caches, and downloaded archives are git-ignored — never commit them.
