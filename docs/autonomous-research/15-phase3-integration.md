# Phase 3 integration

The modeling step of each iteration uses the Phase 3 service directly:

- `PredictionService.register_targets()` then `build_dataset(target)` for
  every enabled target — applied experiments flow through the same
  eligibility gates, unit normalisation and sequence-cluster assignment as
  any other experiment. Nothing is special-cased.
- If a dataset is `ready`, `train_runs(split_strategy="sequence_cluster")`
  runs leakage-safe CV (locked test never used for selection).
- Champion policy is Phase 4 governance (see 13-governance-and-approvals.md)
  over the Phase 3 registry (`RegisteredModel.manifest["oof_metrics"]`).

The loop never triggers Phase 2 transformer inference; protein context is
read from stored descriptors/embeddings/structures only. Real-data training
eligibility still depends on a live PAZy import + embeddings on a networked
machine — on an empty database the loop honestly reports `not_eligible`
datasets and ML gaps instead of fabricating results.
