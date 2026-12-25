# Evidence Integration — Promotion and Dataset Versions

`promote_import(import_id, actor, rebuild=False)`:

1. creates Phase 1 `Experiment` rows for accepted records
   (`value`/`unit` as reported, `normalized_value`/`normalized_unit` from the
   Phase 1 converter, `source="evidence_import:<import_id>"`,
   `source_record_id="<import_id>:<row_number>"`, limitations mentioning the
   import);
2. records a `DatasetVersionChange` (added experiment ids, actor,
   approval status `recorded`);
3. optionally rebuilds Phase 3 datasets for affected targets via the
   existing `PredictionService.build_dataset` (leakage-safe splits remain
   Phase 3's responsibility).

Dataset versions are **immutable**: rebuilds create new version rows;
`diff_dataset_versions(old, new)` reports added/removed experiment ids.
Rollback = rebuild/select the previous dataset version — promoted
experiments are never edited in place. The champion model is untouched by
promotion; it changes only through Phase 3's gated promotion rules.
