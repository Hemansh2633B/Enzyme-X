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
4. Stay within phase boundaries: Phase 1 is the data/research foundation —
   no ESM/training/structure-prediction features yet.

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
(`enzyme-x version --version`), relevant log lines (no secrets), and
whether the failure is live-source related or reproducible offline.
