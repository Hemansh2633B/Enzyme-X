# Applicability Domain (Sprint 5E, §23)

## Reference construction (training data only)

`build_domain_reference(X, embedding_cols, y)` is built from the
training partition and persisted in the registered-model manifest:

- per-feature observed ranges with 10% margin bands;
- embedding centroid + training distance percentiles (p50/p90/p95/p99/max);
- **Mahalanobis**: shrinkage-regularized precision over the embedding
  space with training distance percentiles (Sprint 5);
- **kNN reference**: bounded (≤200) deterministic subsample of training
  embeddings with nearest-neighbour distance percentiles (Sprint 5);
- target value range.

The locked test set never participates in thresholds.

## Assessment

`assess_domain(features, reference)` returns one of
`in_domain | borderline | out_of_domain | insufficient_data` with
per-signal details:

- feature-range violations (outside → out_of_domain; near edge → borderline);
- centroid distance vs p95/p99 (legacy signals, unchanged semantics);
- Mahalanobis distance vs training max (escalates to at least borderline);
- kNN distance vs training max (escalates to at least borderline);
- missing embeddings/features degrade to `borderline`/`insufficient_data`
  — missing data is **never** treated as in-domain.

New Sprint 5 signals escalate only on extremes (beyond the training
maximum), preserving legacy status semantics for existing models while
adding distribution-shift sensitivity for novel sequence clusters.

## Reading results

- `out_of_domain`: predictions are extrapolations; report with explicit
  warnings or withhold depending on the use case.
- `borderline`: usable with caution; uncertainty intervals likely
  optimistic.
- Performance-vs-novelty analysis (metrics binned by domain status /
  cluster novelty) is produced from run artifacts; no such analysis
  exists yet on real data (corpus empty) — protocol defined, awaiting
  eligible data.
