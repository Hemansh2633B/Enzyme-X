# Enzyme-X

An open-source, **evidence-driven** computational research platform for
investigating proteins that degrade plastic. Its initial scientific focus is
PET-degrading enzymes — PETase and related enzyme families (MHETase,
cutinases, and other PET hydrolases).

> **Phase 1 (this release): research engine, scientific literature
> retrieval, and an evidence database.** Enzyme-X discovers plastic-active
> enzymes, retrieves their sequences and metadata, enriches them from
> authoritative databases, finds related publications, extracts structured
> evidence with full provenance, and exports reproducible datasets. It runs
> on an ordinary CPU-only laptop — no GPU is required.

Enzyme-X does **not** claim to have discovered any new plastic-degrading
enzyme, and Phase 1 contains **no** protein language models, structure
prediction, docking, or activity regression. Those belong to later phases;
Phase 1 builds the trustworthy data foundation they will depend on.

## Scientific objectives

1. Discover experimentally characterized plastic-degrading enzymes.
2. Retrieve sequences and biological metadata.
3. Enrich records using authoritative databases (UniProt).
4. Discover related scientific publications (Europe PMC).
5. Organize experimentally reported activity measurements *without
   destroying their original meaning*.
6. Record evidence, provenance, and uncertainty for every assertion.
7. Maintain a reproducible, searchable research database.
8. Export collected research into reusable datasets for future modelling.

## Evidence classification — read this first

Enzyme-X never collapses different kinds of evidence:

| Category | Meaning |
|---|---|
| `experimental` | Experimentally observed (e.g. a structured assay measurement). |
| `curated` | Curated database association (e.g. a PAZy protein–substrate link). |
| `computational` | Computational prediction. **Never** presented as experimental. |
| `literature_assertion` | A publication asserts something, but no supporting experimental detail was directly retrieved — an abstract alone never proves a measured property. |
| `unknown` | Unknown or insufficient evidence. Missing values stay `null`. |

Two integrity rules are enforced throughout the codebase:

* **Oligomer ≠ polymer.** A PAZy `oligomer_only` association is preserved
  verbatim and extracted as an *oligomer-activity* claim. Enzyme-X never
  infers bulk-PET degradation from oligomer processing.
* **Originals are preserved.** Reported measurement values and units are
  stored exactly as published. Phase 1 performs **no** silent unit
  conversion (`normalized_*` fields stay `NULL` until a documented
  conversion is introduced), missing conditions are never guessed, and
  conflicting annotations are kept for review instead of being overwritten.

Every extracted claim carries provenance (source database, source record id,
URL, location in the source, extraction method, timestamp) and starts life
in a **review queue** (`pending`). Nothing machine-extracted becomes accepted
scientific evidence without human review (`enzyme-x evidence review ...`).

## Current Phase 1 capabilities

* **PAZy connector** (primary discovery): paginated/filters protein
  retrieval, detail records, counts, substrates/organisms/literature
  reference data, and FASTA/CSV/JSON bulk exports.
* **PAZy assay dataset import**: downloads and imports the versioned
  assay-level dataset (`pazy_polymer_assays.json.gz`, schema v4.2) with
  checksum, filename, download date, source URL, and a validation report.
* **UniProt enrichment**: accession-based retrieval of sequence, names,
  EC numbers, family, function/catalytic-activity annotations, active
  sites, genes, and cross-references. Matching is by accession only —
  never by name similarity.
* **Europe PMC literature search**: DOI/PMID/PMCID metadata, abstracts,
  open-access flags, and legally accessible open-access full text (XML).
  Paywalls are never bypassed.
* **Research coordinator**: one command runs discovery → enrichment →
  literature → publication matching → evidence extraction → storage, and
  degrades gracefully when a source is unavailable.
* **Deterministic evidence extraction** plus an **optional** local-LLM
  extraction interface (OpenAI-compatible; off by default; LLM claims are
  always machine-marked, pending review, and never experimental truth).
* **Normalized SQLite database** (Postgres-ready models) with Alembic
  migrations, idempotent ingestion, provenance for every record, and
  conflict tracking.
* **CLI** (Typer) and **FastAPI backend** (versioned `/api/v1`).
* **Dataset export** to CSV/JSON with SHA-256 checksums.

### Phase 2 — protein intelligence (current)

* **Sequence validation** (SHA-256 identity, documented normalization;
  originals never modified) and **43 physicochemical descriptors**
  (Biopython ProtParam where standard-only, honest `null`s otherwise).
* **ESM-2 embeddings** (`facebook/esm2_t33_650M_UR50D` flagship, CPU-first, lazy
  loading, no `trust_remote_code`) with overlapping-window coverage for
  long sequences, a content-addressed `.npy` cache keyed by
  sequence+model/tokenizer revision+layer+pooling+windowing+dtype, and
  resumable batch generation with per-record failure isolation.
* **Structure retrieval**: RCSB PDB (experimental) and AlphaFold DB
  (predicted) kept in strictly separate namespaces, with cached,
  checksummed coordinate files.
* **Structural analysis**: Biopython chain parsing, alignment-based
  residue mapping to the stored sequence, coverage/missing-region
  reporting, and pLDDT (predicted) vs B-factor (experimental) summaries
  that are never conflated.
* **Consolidated profiles** with labelled categories and JSON/CSV/NPY
  exports carrying full provenance — the feature layer consumed by
  Phase 3 regression (below).
* New CLI groups (`proteins validate/analyze/profile`, `features`,
  `embeddings`, `structures`, `intelligence`,
  `doctor --check-protein-models`) and API routes
  (`/proteins/{id}/intelligence|features|embeddings|structures`,
  `/models`, `/model-executions`, non-blocking `POST /embeddings/generate`).
  Details: `docs/protein-intelligence/`.

### Phase 3 — prediction & regression

* **Target registry**: PET mass loss (%), TPA release (mM) and MHET
  release (mM) as distinct, precisely defined targets; oligomer assays
  are ineligible for polymer targets and endpoints/units are never merged
  or guessed.
* **Dataset engine**: versioned, immutable modelling datasets built from
  Phase 1 experiments joined to Phase 2 features — unit-aware
  normalization with recorded conversions (originals preserved), explicit
  replicate aggregation, cached-embedding reuse, sequence clustering, and
  published eligibility gates (an ineligible build is persisted with its
  exact missing-evidence reasons, never backfilled).
* **Leakage-safe evaluation**: sequence-cluster / publication /
  combined-strict grouped CV (random splits are diagnostic-only and cannot
  be championed), locked test sets never used for selection, and all
  preprocessing fit inside training folds.
* **Model comparison**: Dummy baselines, Ridge, ElasticNet, RandomForest,
  ExtraTrees, SVR, HistGradientBoosting, Gaussian Process, plus optional
  CatBoost/XGBoost — across eight feature-group ablations (A–H), with
  OOF metrics, per-group breakdowns, residual plots, conformal prediction
  intervals, and an applicability-domain (OOD) assessment per prediction.
* **Append-only registry**: every training run is retained with artifacts
  and checksums; champions are promoted by archiving (never deleting) the
  incumbent. Served predictions are audit-logged and always labelled as
  computational estimates, not experimental evidence.
* New CLI group (`prediction targets|audit|data|train|runs|models`) and
  API routes under `/api/v1/prediction/*`. Details: `docs/prediction/`.

## Current Phase 4 capabilities (autonomous research)

* **EGIR loop** (`enzyme-x research start|run|status|report`): audits
  knowledge, detects deterministic gaps, plans budgeted questions, retrieves
  Europe PMC literature (metadata-only ingestion, DOI/PMID/title dedup),
  extracts *candidate claims*, verifies them deterministically (endpoint
  mapping, unit conversion via Phase 3 rules, duplicate + contradiction
  checks), audits eligibility, rebuilds Phase 3 datasets, retrains
  leakage-safe models, and records a per-area scorecard — no aggregate score.
* **Eight agents** (supervisor, researcher, protein analyst, extractor,
  critic, auditor, predictor, synthesizer) with versioned prompts and strict
  output schemas. Deterministic mode (no LLM) is the default; optional
  OpenAI-compatible providers are budget-capped and every execution is
  recorded. LLM output is advisory — never trusted truth.
* **Governance**: human review (`research review`) → apply
  (`research apply`, experiments keep raw values verbatim) → rollback archives
  (never deletes). Champion promotion defaults to human review
  (`research promote` / `promote-auto`). Hypotheses are dataset-relative
  proposals, explicitly not discoveries. See `docs/autonomous-research/`.

## Supported data sources

| Source | Role | Docs |
|---|---|---|
| PAZy | Primary enzyme discovery + assay experiments | https://www.pazy.eu/api-docs |
| UniProtKB | Accession-based enrichment | https://www.uniprot.org/api-documentation/ |
| Europe PMC | Literature retrieval | https://europepmc.org/RestfulWebService |

Extensible adapter interfaces exist for RCSB PDB, NCBI, and Crossref in
future phases; Phase 1 prioritizes the three sources above.

## Installation

Requirements: Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X
cd Enzyme-X
uv sync --extra dev          # runtime + dev tools (pytest, ruff, mypy)
uv run enzyme-x --help
```

Phase 2 protein intelligence and Phase 3 prediction add optional,
CPU-first extras (the base install never downloads model weights):

```bash
uv sync --extra dev --extra protein --extra structure --extra prediction
# protein: torch + transformers (ESM-2); structure: Biopython
# prediction: scikit-learn + matplotlib; modeling (optional): CatBoost/XGBoost
enzyme-x doctor --check-protein-models   # presence checks only, no downloads
enzyme-x prediction audit                # Phase 3 data-readiness check
```

Or install as a tool/application:

```bash
uv tool install enzyme-x     # if published; or: uv pip install .
```

## Configuration

All configuration is environment-driven — see `.env.example`. Copy it and
adjust as needed; **no API keys are required** for public PAZy, UniProt, or
Europe PMC access.

```bash
cp .env.example .env
```

Key variables: `ENZYME_X_DATABASE_URL`, `ENZYME_X_DATA_DIR`,
`ENZYME_X_LOG_LEVEL`, `ENZYME_X_REQUEST_TIMEOUT`, `ENZYME_X_RETRY_COUNT`,
and the optional `ENZYME_X_LLM_*` settings for a local OpenAI-compatible
model endpoint (Ollama/vLLM/llama.cpp). Leave the LLM settings blank to run
fully without a model.

## First-time initialization

```bash
uv run enzyme-x init        # creates data dirs + applies Alembic migrations
uv run enzyme-x doctor      # checks Python, data dirs, database, optional LLM
uv run enzyme-x database status
```

Local artifacts (SQLite database, HTTP cache, raw downloads, exports) live
under `data/` and are git-ignored. See `data/README.md`.

## Data synchronization

```bash
# PAZy discovery (PET by default; repeat --substrate for several substrates)
uv run enzyme-x sync pazy --substrate PET
uv run enzyme-x sync pazy --substrate PET --substrate PEF --limit 500
uv run enzyme-x sync pazy --substrate PET --download-assays   # + assay dataset

# UniProt enrichment (all stored proteins with accessions, or specific ones)
uv run enzyme-x sync uniprot
uv run enzyme-x sync uniprot A0A0K8P6T7

# PAZy assay experiments only
uv run enzyme-x datasets import-pazy-assays --download
uv run enzyme-x datasets import-pazy-assays path/to/pazy_polymer_assays.json.gz
```

Synchronization is **idempotent**: re-running the same sync updates records
in place and creates no duplicates (verified by the integration tests).

## Research queries

```bash
uv run enzyme-x research "PET-degrading enzymes"
uv run enzyme-x research "PET-degrading enzymes" --substrate PET --limit 100 --literature-limit 10
uv run enzyme-x research "cutinase PET degradation" --no-uniprot
```

A research run: interprets the topic → expands deterministic search terms →
retrieves PAZy records → enriches via UniProt → searches Europe PMC →
matches publications to proteins (shared-DOI matches are distinguished from
textual mentions, with reasons recorded) → extracts classified evidence →
stores everything with provenance → prints a summary. The original topic and
exact query parameters are stored on the ingestion run for reproducibility.
If Europe PMC is unreachable, PAZy records already stored remain queryable.

## Database inspection

```bash
uv run enzyme-x proteins list --substrate PET
uv run enzyme-x proteins show A0A0K8P6T7          # or PAZy id / internal id
uv run enzyme-x evidence list --status pending
uv run enzyme-x evidence review claim_... --status accepted --note "checked against Table 1"
uv run enzyme-x sources list
uv run enzyme-x sources status
uv run enzyme-x datasets list
```

## Dataset exporting

```bash
uv run enzyme-x datasets export --format csv --table proteins
uv run enzyme-x datasets export --format json --table experiments
uv run enzyme-x datasets export --format csv --table all   # one file per table under data/datasets/
```

Exports preserve original values/units, oligomer-only flags, and evidence
classifications, and print a SHA-256 checksum per file.

## API

```bash
uv run enzyme-x serve --host 127.0.0.1 --port 8000
# or: uv run uvicorn enzyme_x.api.main:app --host 127.0.0.1 --port 8000
```

Endpoints (all under `/api/v1`, paginated/filterable): `/health`,
`/sources`, `/sources/status`, `/proteins`, `/proteins/{id}`, `/organisms`,
`/substrates`, `/publications`, `/publications/{id}`, `/experiments`,
`/evidence`, `/evidence/{claim_id}` (+ `POST /evidence/{claim_id}/review`),
`/ingestion-runs`, `/datasets`. Interactive docs at `/docs`. See
`docs/api.md`.

## Testing

```bash
uv run pytest                                   # offline unit + integration tests
uv run pytest --cov=src/enzyme_x --cov-report=term-missing
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/enzyme_x
```

Tests mock external HTTP with fixtures transcribed from the real PAZy /
UniProt / Europe PMC response schemas, so CI never depends on live sources.
Optional live-network tests are marked `network` and skipped by default.

### Offline demonstration

A complete fixture-based walkthrough (init → sync → enrich → literature →
store → list → export → re-ingest with no duplicates):

```bash
uv run python scripts/demo_offline.py
```

For a live demonstration against the real public sources, run the CLI
commands in this README (`init`, `sync pazy --substrate PET`,
`sync uniprot`, `research "PET-degrading enzymes"`, `proteins list`,
`datasets export ...`, then re-run a sync to confirm idempotency). Any
run using `scripts/demo_offline.py` is labelled **offline fixture demo**.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `database is locked` | Stop other Enzyme-X processes using the same SQLite file, or point `ENZYME_X_DATABASE_URL` at a fresh path via `enzyme-x init`. |
| Sync fails with timeouts | Check connectivity; raise `ENZYME_X_REQUEST_TIMEOUT` / `ENZYME_X_RETRY_COUNT`. Stored data remains available offline. |
| `enzyme-x: command not found` | Use `uv run enzyme-x ...` from the checkout, or activate the venv (`source .venv/bin/activate`). |
| Empty search results | Matching a term does not imply activity; try broader terms via `enzyme-x literature search "..." --store`. |
| Want a clean slate | Stop the app and delete `data/` (see `data/README.md`), then `enzyme-x init`. |

## Current limitations

* SQLite is the default database; PostgreSQL is supported by the models
  (set `ENZYME_X_DATABASE_URL`) but not exercised in CI.
* The PAZy assay parser targets schema v4.2 and is tolerant of field-name
  variation; unrecognized payloads are preserved and reported, not guessed.
* Deterministic extraction is keyword/pattern based; it intentionally stays
  conservative (literature text → `literature_assertion`, never experimental).
* The LLM extractor requires a reachable OpenAI-compatible local endpoint
  and is **disabled by default**; everything works without it.
* Phase 1 performs no unit conversions (`normalized_*` stay `NULL`);
  Phase 3 normalization happens only in versioned dataset observations,
  with originals always preserved and conversions recorded.
* Live-source availability depends on PAZy/UniProt/Europe PMC uptime and
  rate limits; retrieval is cached and retry-backed.
* Phase 2 embeddings are computational representations, not measurements;
  chunked (windowed) embeddings approximate — and are labelled as —
  windowed reconstructions, never full-length forward passes.
* AlphaFold predictions are not experimental structures; pLDDT is model
  confidence, never reported as resolution, B-factor, or activity.
* Only ESM-2 is implemented in Phase 2 (650M default; 8M/35M/150M/3B
  selectable); other PLMs are registry-ready but not included.

* Phase 3 predictions are computational estimates from literature-scale
  training data — always served with a conformal interval and an
  applicability-domain status, and never experimental evidence. Model
  quality is bounded by what PAZy/literature conditions actually report;
  ineligible targets report their exact missing-evidence gates instead of
  training on fabricated rows.
* Pickled run artifacts are loaded for serving; only load artifacts from
  your own registry (standard pickle trust boundary).

## Planned future phases

Implemented so far: Phase 1 (research database), Phase 2 (protein
intelligence), Phase 3 (leakage-safe regression/prediction with uncertainty
and applicability-domain checks; see `docs/prediction/`) and Phase 4
(bounded autonomous evidence-gap research with deterministic verification
and human-governed promotion; see `docs/autonomous-research/`).
Planned next: an interactive research dashboard over the evidence graph,
model predictions and dataset-readiness findings.

## Documentation

* `docs/architecture.md` — system architecture
* `docs/research-workflow.md` — research coordinator workflow
* `docs/database-schema.md` — normalized schema + provenance
* `docs/data-sources.md` — PAZy / UniProt / Europe PMC adapters
* `docs/scientific-evidence.md` — evidence classification & review
* `docs/installation.md`, `docs/api.md`, `docs/development.md`
* `docs/phase-2-readiness.md` — Phase 1→2 compatibility audit
* `docs/protein-intelligence/` — Phase 2 user/developer guides (overview,
  sequence validation, features, ESM-2, embeddings, model registry,
  structures, structural analysis, feature store, API, CLI, troubleshooting)
* `docs/phase-3-readiness.md` — Phase 2→3 compatibility audit
* `docs/phase-4-readiness.md` — Phase 3→4 compatibility audit
* `docs/autonomous-research/` — Phase 4 guides (overview, architecture,
  agents/providers, prompts, retrieval, gaps, planning, extraction,
  verification, data-quality audit, hypotheses, scoring, governance,
  orchestration/resume, Phase 3 integration, API, CLI, troubleshooting)
* `docs/prediction/` — Phase 3 guides (overview, readiness/audit, targets,
  units, dataset engine, features, ablation groups A–H, leakage-safe
  splits, models, evaluation, uncertainty, applicability domain, registry,
  API, CLI, troubleshooting)

## License

MIT — see `LICENSE`.
