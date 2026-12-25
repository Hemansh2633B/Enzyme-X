# Contributing to Enzyme-X

Thanks for your interest! Enzyme-X is an evidence-driven research platform;
contributions that preserve scientific traceability are especially welcome.

## Ground rules

1. **Never fabricate scientific data.** No invented proteins, sequences,
   measurements, publications, or DOIs — in code, fixtures, docs, or tests.
   Test fixtures must be synthetic or transcribed from real source schemas
   and clearly used as fixtures.
2. **Preserve provenance and original values.** Normalized records keep
   original units/flags; conflicts are recorded, not overwritten; missing
   values stay `NULL`.
3. **Keep evidence categories distinct** (experimental / curated /
   computational / literature assertion / unknown). Predictions are never
   presented as experiments.
4. Keep changes inside the established architecture (see
   `docs/production/architecture.md`): services own logic, routes/CLI are
   thin adapters, and new capabilities get tests at the same layer.

## Workflow

```bash
uv sync --extra dev
uv run ruff check src tests
uv run ruff format src tests
uv run mypy src/enzyme_x
uv run pytest -q
```

- Open a pull request against `main` with a clear description and tests.
- CI must be green (lint, format, mypy, tests, migrations).
- Run `uv run python scripts/demo_offline.py` after touching the research
  workflow or ingestion.

## Reporting issues

Please include the command you ran, the Enzyme-X version
(`enzyme-x --version`), relevant log lines (no secrets), and
whether the failure is live-source related or reproducible offline.

## Documentation & extension guides

- `docs/development/development-setup.md` — environment setup
- `docs/development/testing.md` — test suites and rules
- `docs/development/release-process.md` — versioning & release checklist
- `docs/development/dependency-policy.md` — adding/upgrading dependencies
- `docs/production/` — architecture, security, deployment, operations

Good first extension points: a new source adapter under
`src/enzyme_x/sources/`, a regression algorithm in
`src/enzyme_x/prediction/models/`, a graph relationship type in
`knowledge_graph/types.py`, an evidence validation rule in
`evidence_integration/service.py`, or a dashboard view in `frontend/src/`.
Each needs fixtures/tests and a docs note.
