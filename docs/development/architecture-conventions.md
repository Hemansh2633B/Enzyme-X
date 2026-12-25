# Architecture Conventions

(from `docs/production/architecture.md`, contributor view)

- Services depend on repositories/config/core — never on FastAPI/Typer.
- New scientific logic goes in a service module with unit tests; routes/CLI
  stay thin adapters.
- Cross-system writes go through validated services (promotion, apply,
  retrain gates); agents and imports never write trusted rows directly.
- Bounded everything: paginate lists, cap traversals/batches/imports.
- Provenance is mandatory: every created record carries source + version
  metadata; every artifact carries a checksum.
- Config via `Settings` only; secrets only via env; log through
  `get_logger` (redaction filter is global).
