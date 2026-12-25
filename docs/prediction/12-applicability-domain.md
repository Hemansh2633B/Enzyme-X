# Applicability domain — knowing when not to trust the number

A regressor happily extrapolates. The applicability domain
(`enzyme_x.prediction.domain.applicability`) grades each prediction
against the *training* distribution before the number is believed.
The reference (feature ranges, embedding centroid + distance percentiles,
target range) is built from the training rows only and persisted in the
registered-model manifest.

## Statuses

| Status | Meaning |
|---|---|
| `in_domain` | features within training ranges; embedding distance ≤ p95 |
| `borderline` | features near a range edge (within 10% margin band), or embedding distance p95–p99, or embedding missing while the model expects one |
| `out_of_domain` | any feature beyond range+margin, or embedding distance > p99 |
| `insufficient_data` | too few observed features to judge (<50% of expected numeric present, or nothing observed when the model is embedding-based) |

Missing is never treated as in-domain: with almost nothing observed, the
honest answer is `insufficient_data`, and the API/CLI say so in warnings.

## Signals combined

1. **Feature ranges** — per-column observed min/max with a 10%-of-span
   margin band separating `borderline` from `out_of_domain`.
2. **Embedding distance** — Euclidean distance to the training centroid;
   percentiles p50/p90/p95/p99/max from training rows. Only when the model
   actually uses embeddings (config blocks) and a cached embedding exists
   for the candidate.
3. **Evidence fraction** — observed/expected numeric features, returned
   with every assessment for transparency.

Reasons are human-readable and machine-greppable, e.g.
`features_outside_training_range:cond_temperature_c`,
`embedding_distance_above_training_p99`.

## Using it

Every `predict` response (CLI + API) includes `domain` {status,
observed_fraction, embedding, reasons} and escalates `warnings` for
`out_of_domain` / `insufficient_data`. Recommended policy for downstream
users: treat `out_of_domain` predictions as hypotheses requiring
experimental confirmation at mild conditions — never as measurements.
