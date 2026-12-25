# Phase 2 readiness audit

Result of the mandatory repository audit performed before Phase 2 work
(Phase 1 commit `e4a8c02` on branch `arena/afcd2268-enzyme-x`).

## Verified (executed, not assumed)

| Phase 1 requirement | Evidence |
|---|---|
| Protein record storage | `Protein` model + `IngestionService.upsert_protein`; audit insert succeeded |
| Amino-acid sequence storage | `proteins.sequence` (Text), `sequence_length`, `sequence_md5` populated on import |
| Stable protein identifiers | Internal UUID `id`; retrieval by internal id verified in audit (`ProteinService.get(internal_id)`) |
| Source provenance | `data_provenance` rows written per imported record (source, source record id, URL, timestamp, transformation version, SHA-256 content checksum, raw payload) — verified in audit |
| Database migrations | Alembic `0b2f95072714_initial_schema`; `alembic upgrade head` verified against an empty database |
| Configuration system | `enzyme_x.config.Settings` (env-prefixed, `.env` support, data-dir derivation) |
| Repository layer | `enzyme_x.database.repositories` (proteins, publications, experiments, evidence, provenance, sources, runs, datasets) |
| Automated tests | 50 passed, 1 skipped (opt-in network test) at audit time |
| Functional CLI | Typer app `enzyme-x` (init/doctor/sync/research/proteins/evidence/datasets/database/serve…) |
| Local data directory | `data/` with `cache/`, `raw/`, `datasets/` subdirs; git-ignored artifacts |

## Compatibility notes for Phase 2

- Phase 1 sequences are normalized (whitespace/`*` stripped, uppercased) at
  import time with MD5 checksums. Phase 2 therefore validates the stored
  normalized sequence and records a **SHA-256** checksum plus the Phase 1
  MD5 where available; originals remain untouched in `proteins.sequence`.
- Phase 1 `Protein.annotations`/`external_refs` JSON columns already carry
  cross-references (e.g. PDB ids from UniProt), which Phase 2 structure
  search can use as *leads* — mappings are still sequence-validated.
- No competing database architecture exists; Phase 2 adds new tables via a
  new Alembic migration and new repositories/services on the same
  SQLAlchemy session layer.
- Heavy ML dependencies are **optional** (`--extra protein`); the default
  install (and CI) stays CPU-light and GPU-free.

## Stage gate

Phase 1 is present and functional locally. Phase 2 proceeds on that
foundation without replacing any Phase 1 models, commands, or endpoints.
