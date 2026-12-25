# Database schema

SQLite by default (`data/enzyme_x.db`); PostgreSQL via
`ENZYME_X_DATABASE_URL` with no model changes. Schema is managed with
Alembic (`enzyme-x init` runs `alembic upgrade head`; migrations live in
`src/enzyme_x/database/migrations/`).

## Entities

| Table | Purpose | Key constraints |
|---|---|---|
| `organisms` | Organism + taxonomy (NCBI taxid unique) | `uq_organism_taxid` |
| `substrates` | Plastic substrates (PET, PEF, PLA, …) | `uq_substrate_name` |
| `proteins` | Normalized proteins: name, synonyms, sequence + length + MD5, UniProt accession (unique), genes, EC numbers, family, organism FK, strain, verified flag, source/source-id (unique pair) | `uq_protein_source_id`, `uq_protein_uniprot_accession` |
| `protein_substrate_associations` | Protein↔substrate with `oligomer_only` + verification + evidence type + supporting DOIs | `uq_protein_substrate` |
| `publications` | DOI (unique), PMID (unique), PMCID (unique), title, authors, journal, year, abstract, OA/full-text flags | |
| `protein_publications` | Protein↔publication links with relationship type (incl. `literature_match:strong/textual`) | PK(pair) |
| `experiments` | Reported measurements with original value/unit preserved, optional normalized pair (NULL in Phase 1), temperature/pH/duration/enzyme concentration, assay method, material category (polymer vs oligomer), evidence status | `uq_experiment_source_record` |
| `evidence_claims` | Traceable claims: claim_id, protein/publication/substrate FKs, claim type, content, extracted text, source location JSON, extraction method, review status, evidence type, experimental-validation flag | `uq_evidence_dedup_key` |
| `data_sources` | Per-source last success/failure + status | `name` unique |
| `ingestion_runs` | Run trace: source, operation, parameters, counters, errors, dataset version/checksum | |
| `data_provenance` | One row per (entity, content checksum): source, source record id, URL, retrieval time, transformation version, dataset version, raw payload | `uq_provenance_entity_checksum` |
| `imported_datasets` | Versioned downloads (PAZy assays): filename, URL, checksum (unique), record/assay counts, validation report | |
| `annotation_conflicts` | Divergent external annotations kept for review instead of overwritten | |

## Integrity rules

* Foreign keys with `ON DELETE CASCADE/SET NULL` as appropriate; proper
  indexes on external identifiers and filter fields.
* Idempotency is enforced at three levels: unique constraints, strong-id
  upsert logic in `IngestionService`, and checksum-deduplicated provenance.
* Missing scientific values are `NULL` — distinguishable from zero.
* Raw payloads live only in `data_provenance.raw_payload`, separate from
  normalized columns.
