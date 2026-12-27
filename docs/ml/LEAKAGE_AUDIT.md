# Leakage Audit (Sprint 5D, §21E)

`enzyme_x.prediction.evaluation.leakage.audit_leakage` +
`enzyme-x prediction leakage-audit --target X --strategy S`.

## Checks

Row level:

- identical sequence SHA-256 attached to multiple protein records
  (clustering must key on sequence, not protein id);
- duplicate replicate-group rows after aggregation (builder grouping
  failure);
- unknown publication years (fatal for chronological claims) and
  unknown publications (fatal for leave-one-publication-out claims);
- target-derived feature columns (name heuristic over
  `value_raw`/`unit_raw`/target fragments) — **critical**.

Per-fold (when splits are supplied):

- sequence SHA straddle across train/test — **critical**;
- replicate-group straddle — **critical**;
- publication straddle (high; informational under `publication` strategy);
- cluster straddle (high under `sequence_cluster`).

Verdict: `leakage_detected` if any critical finding exists, else
`no_critical_leakage`. Findings are reported with counts and fold
indices; the audit never rewrites splits silently.

## What the audit cannot see

Preprocessing leakage (scalers/PCA/imputers fit on full data) leaves no
trace in rows. It is prevented **structurally**: pipelines are rebuilt
per fold by factories that only receive training-fold data, and tests
assert fold-local fitting (transformers' statistics match the training
fold, not the full frame). Target leakage through future information
(e.g. post-assay annotations) is a feature-design review item, guarded
by the column-name heuristic plus the conditions-schema whitelist.

## Normalisation/aggregation leakage specifics

- Unit conversion happens per-measurement at build time with recorded
  methods (no cross-row statistics).
- Replicate aggregation (median/mean per replicate group) happens
  before splitting, and replicate groups are the atomic unit the audit
  verifies never straddle.

## Wiring

`PredictionService.leakage_audit` builds the dataset (honest
`not_eligible` when gates fail), computes the strategy's folds, and
returns row+split audits with the split metadata. Run it before
believing any number.
