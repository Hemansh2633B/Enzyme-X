# Data sources

All adapters share `HttpSourceClient` (`src/enzyme_x/sources/base.py`):
configurable timeouts, exponential-backoff retries with jitter (honouring
`Retry-After`), HTTP 429/5xx handling, an identifiable `User-Agent`, and a
local file cache with `ETag`/`Last-Modified` conditional revalidation.
Failures surface as `SourceUnavailableError`/`SourceResponseError` so
callers degrade gracefully. Adapters return normalized records; they never
write to the database.

## PAZy (primary discovery)

Base: `https://api.pazy.eu/api` — https://www.pazy.eu/api-docs

Supported endpoints: `/proteins/` (paginated, repeatable `substrate` +
`substrate_mode`, `accession`, `organism`, `domain`, `phylum`, `doi`,
`verified`, `has_sequence`, `exclude_oligomer_only`, `name`, `sort`, `dir`,
`limit`, `offset`), `/proteins/{id}/`, `/proteins/counts/`,
`/proteins/fasta|csv|csv-sequences|json/`, `/filters/`, `/organisms/`,
`/strain-identifiers/`, `/substrates/`, `/literature/`.

Normalization preserves: synonyms, sequence + computed/reported MD5 and
length (mismatches logged), UniProt accession + accession list, organism +
taxonomy id, strain identifier, verification status, and per-substrate
`oligomer_only` flags (extracted later as oligomer-vs-polymer claims).

### Assay dataset

Assay-level experimental tables are **not** in the REST API. Enzyme-X
downloads the versioned dataset discovered at
https://www.pazy.eu/activities:

* File: `https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz`
  (schema v4.2; 639 records / 7,740 assays at discovery time)
* Import: `enzyme-x datasets import-pazy-assays --download` or a local path.
  The importer records filename, source URL, download date, SHA-256,
  schema version, counts, and a validation report in `imported_datasets`;
  original files are preserved on parse failure.
* Parser: `enzyme_x.datasets.importers.pazy_assays.parse_pazy_assay_payload`
  (tolerant of field-name variation; unknown fields retained in raw payload).

## UniProtKB (enrichment)

Base: `https://rest.uniprot.org/uniprotkb`

Accession-based `GET /{accession}` and query search with cursor pagination,
plus FASTA. Normalization extracts recommended/short/alternative names, EC
numbers, genes, organism + lineage, sequence, FUNCTION / CATALYTIC ACTIVITY
/ SIMILARITY(family) comments, active-site features, and cross-references —
with evidence preserved in the raw payload. Matching into existing proteins
is by **accession only**; ambiguous/contradictory annotations become
`annotation_conflicts`.

## Europe PMC (literature)

Base: `https://www.ebi.ac.uk/europepmc/webservices/rest/`
(https://europepmc.org/RestfulWebService)

`GET /search` with `cursorMark` pagination and `resultType=core` returns
DOI/PMID/PMCID, title, authors, journal, year, abstract, publication types,
and open-access flags. Full text (`GET /{PMCID}/fullTextXML`) is retrieved
only for open-access articles; paywalls are never bypassed. Abstract-derived
claims are classified `literature_assertion`, never experimental.

## Future adapters

RCSB PDB, NCBI, and Crossref are planned behind the same
`BaseSourceAdapter` interface; they are intentionally not stubbed in Phase 1.
