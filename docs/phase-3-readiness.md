# Phase 3 readiness audit (Milestone A)

Audit date: 2026-12-24. Method: code inspection + live execution against a
throwaway database seeded from the repository's schema-real fixtures
(`pazy_proteins_page.json`, `pazy_assays.json`). No records were invented;
synthetic test data used later is labelled as such and never mixed with
real datasets.

## Git / branch state

- Branch `arena/afcd2268-enzyme-x`; Phase 1 commit `e4a8c02`, Phase 2
  commits `f15f816` + `672838e` (flagship ESM-2 650M default) on the remote.
- Working tree verified file-complete for Phases 1–2.

## Phase 1 — VERIFIED operational

| Capability | Evidence |
|---|---|
| Protein identities + sequences | PAZy fixture ingestion → 2 proteins with sequences/accessions |
| Publications | linked on imported experiments (`publications_created`/matched in workflow) |
| Experimental assays | PAZy assay importer (schema v4.2) → `Experiment` rows with endpoint/value/unit/conditions/material category/dataset version preserved verbatim (`normalized_*` NULL by design in Phase 1) |
| Evidence provenance | `DataProvenance` rows + source record ids on every import |
| Test suite | **126 passed, 1 skipped** (network-marked) at audit time |

Live audit extract (fixture-seeded DB): 3 experiments — endpoints
`mass_loss_percent` (%), `TPA_concentration` (mM), `MHET_concentration`
(mM); temperature/pH present on all, duration on 2; the oligomer-category
MHET assay is correctly excluded from PET-polymer targets by the Phase 3
target registry's material-category rule.

## Phase 2 — VERIFIED operational

- Validation returns `valid` with SHA-256 for stored sequences.
- `analyze_protein` persists 43 physicochemical descriptors with provenance.
- Embeddings generate/retrieve from the content-addressed cache (verified
  with the offline fixture model; real 650M checkpoint downloads on the
  user's machine/CI with Hugging Face access — this sandbox's egress
  allowlist excludes Hugging Face, and the adapter is fully tested with a
  real tiny `EsmModel` + monkeypatched load path).
- Structural metadata (RCSB/AlphaFold + analyses) queryable via repositories.

## Phase 3 prerequisites — gaps found (and how Phase 3 handles them)

1. **No bulky real dataset in-repo (by design).** The live PAZy assay
   archive (latest snapshot 2026-10-27: 639 records, 7,740 assays,
   SHA-256 `123f058a…` per the official manifest) is downloaded at import
   time via `prediction data import-pazy` (manifest resolution + checksum
   verification, then the existing Phase 1 importer). Until that import
   runs, dataset builds on an empty experiment table honestly report
   *not eligible* (§5.4 gates) instead of fabricating rows.
2. **Phase 1 stores raw units only** (`normalized_*` NULL). Phase 3 adds a
   unit-aware normalization layer that writes normalized values into
   dataset observations — originals untouched.
3. **No ML stack previously.** Added optional extras: `prediction`
   (scikit-learn, matplotlib) and `modeling` (catboost, xgboost). Core
   install stays light; pandas/numpy/scipy were already core.
4. **Sequence clustering for leakage control** did not exist. Phase 3
   implements greedy k-mer/alignment clustering with optional MMseqs2.

## Conclusion

Phases 1–2 are operational and compatible. Phase 3 proceeds on top of the
existing models/services without duplicating tables. Real-data training
eligibility is unknown until the PAZy archive is imported on a
network-enabled machine; the pipeline therefore (a) reports readiness
gates explicitly and (b) is exercised end-to-end on clearly-labelled
synthetic data in tests.
