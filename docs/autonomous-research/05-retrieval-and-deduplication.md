# Retrieval and deduplication

`research/retrieval.py` defines a sync `LiteratureSearcher` protocol.
Production uses `EuropePMCSearcher` (Phase 1 adapter, async→sync bridge that
is safe inside or outside a running event loop); tests inject `FakeSearcher`.

For each planned query (bounded by `research_max_searches_per_iteration`,
default 10):

1. A `research_searches` row records provider, query + hash, parameters.
2. Results are ranked deterministically (query-term hits, DOI presence, year)
   — primary research first, never by model preference.
3. New publications are ingested as **metadata only** via the Phase 1
   `IngestionService` (no measurements are created here).
4. Deduplication identities: DOI → PMID → PMCID → normalised title+year,
   checked against the database, earlier searches in the session, and the
   current batch. Counts (new/duplicate) are stored on the search row.

Candidate claims carry a global `dedup_key` (SHA-256 over publication,
protein, substrate, endpoint, value, unit, source text) with a unique
constraint, so re-running an iteration never duplicates staged claims.
