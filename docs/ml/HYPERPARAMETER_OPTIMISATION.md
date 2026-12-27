# Hyperparameter Optimisation (Optuna, Sprint 5C)

## Integration

`enzyme_x.prediction.models.optuna_search` (optional `optuna` extra —
deliberately outside `all`/`full`; sklearn randomized search remains the
dependency-free fallback):

```bash
enzyme-x prediction optimize --target tpa_release --model ridge --trials 24
# API: POST /api/v1/prediction/optimization (bounded, synchronous like training;
#      large budgets belong to the CLI/scheduler path)
```

## Protocol guarantees

- **Objective = group-aware CV MAE** (`sequence_cluster` by default;
  publication/chronological/combined_strict available). Locked test
  rows are separated *before* the study starts (same holdout machinery
  as training) and never scored, tuned on, or reported.
- **Seeded TPE** (`TPESampler(seed=…)`, multivariate) — studies are
  reproducible; `storage=` persists the study (SQLite URL) for resume.
- **Budgets**: `n_trials` + optional `timeout_seconds`; every trial is
  recorded (params, value, state) including failures — the export is
  the audit trail.
- **Pruning**: intermediate per-fold MAE is reported to Optuna between
  folds (`trial.report`/`should_prune`), so hopeless trials stop early.
- **Search spaces are small on purpose** (`OPTUNA_SPACES`): log-uniform
  regularization strengths, bounded tree sizes. Enormous spaces on tiny
  grouped datasets manufacture selection overfitting, not insight.

## Nested evaluation (honest estimates)

`nested_group_evaluation`: outer group folds × inner Optuna per outer
train partition; outer test folds are scored once with that fold's best
configuration. Requires ≥6 independent groups — below that it returns
`insufficient_data` with the reason, because a biased "estimate" is
worse than no estimate. The plain CV optimum from `run_optuna_study` is
explicitly labelled a **selection statistic**, never an unbiased
performance claim.

## Resource awareness

Trial budgets are the caller's responsibility against the resource
planner (`hpc resources --workload hyperparameter_optimization` gives
bounded-CPU guidance); inner estimators keep `n_jobs` explicit so outer
parallelism × inner threads stays within the affinity budget
(`hpc/parallel.thread_budget`). Study runtime and trial count are
recorded in the result.
