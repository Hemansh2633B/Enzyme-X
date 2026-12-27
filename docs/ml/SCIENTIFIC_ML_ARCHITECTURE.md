# Scientific ML Architecture (Sprint 5)

The prediction stack (`src/enzyme_x/prediction/`) learns from
experimental degradation measurements under strict leakage discipline.
Sprint 5 extends — never replaces — the Phase 3 architecture:

```text
Versioned dataset (builder; eligibility gates, no relaxation)
  → feature blocks (conditions / descriptors / embedding / structure)
  → fold-local pipelines (impute/scale/PCA inside the training fold)
  → catalogue estimators (dummy → linear → kernel/GP → trees/boosting
     → MLP → ensembles → multi-task heads)
  → group-aware CV (sequence_cluster | publication | combined_strict |
     chronological | random-diagnostic-only)
  → uncertainty (conformal family + ensemble/GP spread, coverage-audited)
  → applicability domain (training-only reference; distance signals)
  → experiment registry (sealed manifests, equivalence-checked compare,
     protocol-bound champion promotion)
```

Integration points with the HPC engine: training/evaluation/optimisation
are scheduler tasks with deterministic identities; runs produce sealed
experiment manifests consumable by the job store and dashboard.

## Non-negotiables preserved

- Locked test rows never participate in fitting, tuning, calibration or
  applicability-domain estimation.
- All learned preprocessing is fit inside training folds.
- PET mass loss / TPA release / MHET release are never merged (separate
  targets, units, eligibility).
- Predictions are computational; synthetic data is plumbing evidence
  only and is flagged everywhere it appears.

## Status

Catalogue, fusion configurations, Optuna search (optional dep),
chronological splits, leakage audit, conformal audit methods, extended
applicability domain, experiment manifests/comparison: implemented and
unit/integration-tested on synthetic plumbing data. **No scientific
benchmark exists yet** — the experimental corpus in this deployment is
still empty (Sprint 1 gates intact). Protocols:
../science/REPRESENTATION_BENCHMARKS.md, FEATURE_ABLATION.md.
