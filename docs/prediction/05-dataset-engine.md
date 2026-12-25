# Dataset engine — from experiments to modelling rows

`enzyme-x prediction data build --target <key>` builds an immutable,
versioned dataset (`prediction_datasets` + `dataset_observations`) for
exactly one target. Rebuilding creates version N+1; old versions are
never mutated and remain usable for reproduction.

```bash
enzyme-x prediction data build --target tpa_release --aggregation median
enzyme-x prediction data build --target pet_mass_loss --embedding-model esm2
enzyme-x prediction data list --target tpa_release
enzyme-x prediction data show <dataset-id>
```

## Build steps

1. **Map & filter.** Every stored experiment is mapped through the target
   registry (docs §03). Experiments for other targets are counted and
   ignored; mapped-but-ineligible rows are excluded with reasons
   (material category, substrate, non-experimental evidence, …).
2. **Normalize.** Numeric value (or stored Phase 1 normalized value when
   present) is converted to the target's canonical unit (docs §04).
   Unknown/incompatible units and non-numeric/censored values are excluded
   with reasons. Original value/unit/endpoint are kept on the observation.
3. **Conditions.** Structured features are extracted from typed columns +
   `conditions`/`substrate_properties` JSON (temperature, pH, duration in
   hours, enzyme loading, substrate concentration, crystallinity, particle
   size, pretreatment, buffer, assay method, material). Missing stays
   missing — never filled with assumed standard conditions.
4. **Replicate aggregation.** Rows sharing protein + publication +
   normalized-condition signature form one replicate group and collapse to
   a single observation (`--aggregation median|mean|first`, default
   median) with `{n_replicates, values, experiment_ids}` provenance.
   Replicates are never independent proteins.
5. **Phase 2 joins.** Descriptors come from the stored Phase 2 feature set
   when present, else deterministic on-the-fly extraction (recorded in the
   manifest counts). Embeddings are loaded **read-only from the Phase 2
   cache** (`--embedding-model <model_name>`) — the builder never runs a
   transformer. Structure features (coverage, mean pLDDT *or* mean
   B-factor, namespaces never mixed) come from the latest analysis.
6. **Clustering.** Included proteins are clustered at the identity
   threshold (default 0.9; MMseqs2 when available, greedy k-mer/alignment
   fallback) for leakage-safe grouping (docs §08).
7. **Eligibility gates** (docs §02) set `ready` / `not_eligible`.

## Artifacts

Under `derived/prediction/datasets/<target>/v<N>/`:

- `dataset.json.gz` — manifest (builder version, thresholds, clustering
  method + assignments, exclusion reasons, target definition) + all rows.
- `embeddings.npy` — aligned embedding matrix when requested (NaN rows =
  missing), float32.

Both files' SHA-256 checksums are stored on the dataset row.
`is_synthetic` is set when all source experiments are `synthetic_test`
(test fixtures), so synthetic and real data can never be confused.

## Exclusions are data, not noise

`dataset.summary.exclusion_reasons` counts every rejected row by reason
(e.g. `unknown_unit`, `dimension_mismatch`, `material_category_ineligible`,
`non_numeric_or_missing_value`) with example experiment ids. A build that
excludes 40% of rows should prompt a data-quality conversation, not a
quiet proceed.
