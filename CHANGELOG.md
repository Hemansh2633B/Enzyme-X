# Changelog

All notable changes to Enzyme-X are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions
follow [Semantic Versioning](https://semver.org/).

## [0.1.0] — Phase 1

### Added

- Project foundation: `src/`-layout package (`enzyme_x`), `uv` packaging,
  Typer CLI entry point `enzyme-x`, environment-based configuration, and
  structured logging.
- Source adapters with retry/backoff/caching HTTP client:
  PAZy (proteins, counts, filters, organisms, substrates, literature,
  FASTA/CSV/JSON exports, assay dataset download), UniProtKB
  (accession enrichment), Europe PMC (search, DOI/PMID import, OA full text).
- PAZy assay dataset importer (schema v4.2) preserving original
  values/units, dataset version, checksum, and validation reports.
- Normalized SQLAlchemy model set (proteins, organisms, substrates,
  publications, experiments, evidence claims, sources, ingestion runs,
  provenance, imported datasets, annotation conflicts) with Alembic
  migrations; SQLite default, PostgreSQL-ready.
- Idempotent ingestion service: strong-identifier upserts, conflict
  recording, checksum-deduplicated provenance.
- Research coordinator: topic → PAZy → UniProt → Europe PMC → matching →
  deterministic evidence extraction → storage, with graceful degradation.
- Evidence extraction: deterministic extractor + optional local-LLM
  interface (disabled by default; machine claims always pending review,
  never experimental ground truth).
- FastAPI application (`/api/v1`) with validated schemas, pagination,
  filters, and evidence-review endpoint.
- CLI commands: `init`, `doctor`, `version`, `sources list|status`,
  `sync pazy|uniprot`, `literature search|import`, `research`,
  `proteins list|show`, `evidence list|review`, `datasets list|export|import-pazy-assays`,
  `database status`, `serve`.
- Dataset CSV/JSON exporters with SHA-256 checksums; offline demo script
  (`scripts/demo_offline.py`).
- Test suite (unit + offline integration, respx-mocked HTTP, real-schema
  fixtures), GitHub Actions CI (ruff, format, mypy, tests, coverage,
  migration check), pre-commit config, and documentation under `docs/`.

### Scientific-integrity notes

- Oligomer-only PAZy associations are preserved and never upgraded to
  polymer-degradation evidence.
- No unit conversion in Phase 1; original reported values/units retained.
- No fabricated proteins, sequences, measurements, or publications.
