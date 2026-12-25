# Readiness audit — what data do we actually have?

Phase 3 starts from evidence, not assumptions. Two audits exist:

1. **Phase 3 readiness audit** (`docs/phase-3-readiness.md`, Milestone A):
   verified Phase 1 linkage (protein ↔ experiment ↔ publication),
   Phase 2 feature/embedding retrieval, and schema compatibility before
   any modelling code was built on top.
2. **Runtime data audit** (`prediction audit` / `GET /prediction/audit`):
   read-only descriptive counts over the *current* database — stored
   experiments by endpoint/unit/evidence/material category, linkage
   coverage, condition presence, and a preview of how stored endpoints map
   to registered targets.

## Interpreting the audit

```bash
enzyme-x prediction audit
```

Ready-looking signals: experiments with numeric values **and** units,
linked proteins with sequences, linked publications, temperature/pH/
duration present. Warning signs: `normalized_*` NULL everywhere is
expected (Phase 1 stores raw values; Phase 3 normalizes at dataset-build
time). Endpoints under `unmapped:` in `target_mapping_preview` will be
excluded from datasets with recorded reasons.

## Eligibility gates (§5.4)

A dataset build is only `ready` when **all** hold (configurable via
`ENZYME_X_PREDICTION_*`):

| Gate | Default | Meaning |
|---|---|---|
| aggregated observations | ≥ 30 | after replicate aggregation |
| independent proteins | ≥ 10 | distinct proteins, not rows |
| linked publications | ≥ 3 | distinct non-null `publication_id`s |
| sequence clusters | ≥ 3 | distinct clusters at identity threshold |

An ineligible build is still persisted (status `not_eligible`) with every
failing gate listed — that record *is* the dataset-readiness finding. It
states exactly what evidence is missing. Rows are never fabricated and
models are never repeatedly retrained until a score looks good.

## Getting real data in

```bash
enzyme-x prediction data import-pazy   # manifest-resolved, SHA-256 verified, Phase 1 importer
enzyme-x prediction audit
enzyme-x prediction data build --target tpa_release
```

Until an import has run, builds on an empty experiment table honestly
report `not_eligible` with all four gates failing. Tests exercise the
pipeline on clearly-labelled synthetic data (`is_synthetic` flagged in
every manifest/run) that never mixes with real datasets.
