# Feature store & consolidation

Modules: `protein_intelligence.consolidation.profile`,
`ProteinIntelligenceService.get_profile`, tables `protein_feature_sets`,
`protein_embeddings`, `sequence_analyses`, `structure_analyses`.

## Consolidated profile

`get_profile(protein)` assembles one JSON document with **separate,
labelled categories** — values are never flattened into a single untyped
vector:

```json
{
  "profile_version": "1.0.0",
  "feature_schema_version": "1.0.0",
  "protein": {"id": "...", "uniprot_accession": "...", "sequence_sha256": "...", ...},
  "categories": {
    "sequence_descriptor": [ /* 43 FeatureValue records with provenance */ ],
    "protein_embedding":   [ /* model/revision/dimension/artifact records */ ],
    "structural_descriptor": [ /* structures + analyses */ ]
  },
  "sequence_validation": { ... },
  "feature_sets": [ ... ],
  "scientific_notes": [ ... ]
}
```

Structural confidence (pLDDT/B-factor summaries) rides inside each
structure's analysis entry under `confidence_kind`, keeping the two
namespaces apart. Scientific notes restate the interpretation limits on
every export.

## Exports

| Format | Command | Contents |
|---|---|---|
| JSON profile | `intelligence report --output p.json` / `intelligence export --format json` | Full consolidated profile + notes |
| CSV descriptors | `intelligence export --format csv --output f.csv` | Long-format, one row per descriptor, with category/unit/method/software/version/SHA-256/timestamp columns |
| NPY bundle | `intelligence export --format npy --output dir/` | `pooled.npy` + `metadata.json` (model, revision, dimension, checksums, category label) |

All exports are deterministic for a given database state (sorted JSON
keys; fixed CSV columns) and return SHA-256 checksums, so Phase 3 datasets
can pin exact artifact versions. Parquet was considered and deferred: the
descriptor table is small, CSV is universally readable, and embeddings are
already binary `.npy`; add Parquet only if a bulk matrix export appears.

## Feature sets table

`protein_feature_sets` registers each feature artifact (path relative to
the data dir, checksum, descriptor count, extractor version) under a
unique (protein, sequence SHA-256, schema version, category) key. Because
sequence identity is the SHA-256, a sequence correction creates a *new*
feature set instead of overwriting history.

## Downstream contract (for Phase 3)

Consumers should join on `(protein_id, sequence_sha256)` and pin
`feature_schema_version` + embedding `cache_key`. Descriptor nulls are
meaningful (method not applicable / not installed) and must not be
zero-filled silently.
