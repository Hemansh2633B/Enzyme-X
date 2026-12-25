# Knowledge Graph — Relationships and Provenance

Relationships are validated against a registry
(`RELATIONSHIP_REGISTRY` in `knowledge_graph/types.py`): each relationship
type declares permitted source types, target types and a default evidence
kind. Invalid combinations are rejected at build time and reported by the
quality validator.

Examples:

| Relationship | From → To | Evidence kind |
|---|---|---|
| `MEASURES` | assay → measurement | experimental |
| `SUPPORTS` | publication/measurement → claim | literature |
| `CONCERNS_PROTEIN` | claim/prediction/hypothesis → protein | literature/computational |
| `APPLIED_AS` | candidate claim → measurement | experimental |
| `TRAINED_ON` | model → training_dataset | direct |
| `DERIVED_FROM` | dataset → measurement | direct |
| `FROM_SOURCE` | entity → data_source | direct |

## Provenance fields (every edge)

`source_database`, `source_record_id`, `evidence_ref` (JSON detail),
`confidence`, `review_status`, `evidence_status`, `graph_version`.
Edge identity is `(source, target, relationship_type, source_record_id)`,
which makes synchronization idempotent and prevents duplicate edges.

## Interpretation guardrails

- A claim→protein edge states that a source *asserts* something about a
  protein; it is not confirmed activity.
- Substrate association edges describe experimental conditions, not proof
  that a substrate is degraded unless a measurement says so.
- Predictions are always `computational` edges to `prediction` nodes.
