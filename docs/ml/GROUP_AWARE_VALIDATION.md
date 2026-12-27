# Group-Aware Validation (Sprint 5D, §21)

## Strategies

| Strategy | Grouping | Claim it supports |
|---|---|---|
| `sequence_cluster` | sequence-identity clusters (builder clustering) | generalisation to unseen sequence families |
| `publication` | publication id | generalisation to unseen studies/labs |
| `combined_strict` | connected components over cluster+publication | both simultaneously |
| `chronological` | publication year, expanding window | temporal generalisation (train past → test future) |
| `random` | none | **diagnostic only** — training warns; never a headline result |

Strict (locked) holdout uses the same grouping via
`GroupShuffleSplit` (or latest-year for chronological) and is excluded
from fitting, tuning, calibration and domain estimation.

## Chronological evaluation (new)

`make_chronological_splits`: for each year Y (from the second distinct
year), train on years < Y, test on Y. Rows with unknown publication year
are excluded from every fold and counted in metadata — never assigned a
fabricated year. Requires ≥3 distinct known years; otherwise
`estimable=false` with the reason. Publication years flow from the
`publications` table into modelling rows at build time (additive row
field); assay dates are not modelled separately because PAZy records
publication provenance, not lab-notebook dates.

## Strict sequence novelty

Cluster thresholds (30/50/70/90% identity) are a *dataset-build*
decision (`cluster_threshold` in the builder; mmseqs2 when available,
deterministic fallback otherwise) recorded in the dataset manifest —
comparing runs across thresholds is a protocol difference and the
experiment comparison flags it via dataset identity. Default remains
the conservative near-duplicate grouping unless a study explicitly
registers a stricter threshold.

## Estimability honesty

Every strategy reports `estimable=false` + reason when groups are too
few. The system never silently falls back to random splitting: if a
strict split is not estimable, the run record says so.

## External evaluation

No independently sourced external benchmark exists in this deployment
yet. The protocol (same target/unit definitions, disjoint publications
*and* sequences from training, pre-registered metrics) is defined here
so a future PAZy-external or lab-partner dataset can be adopted without
re-deriving rules; until then, external claims are not made.
