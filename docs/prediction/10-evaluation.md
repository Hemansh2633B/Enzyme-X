# Evaluation — metrics with their methodology attached

Metrics without dataset size and validation method are marketing. Every
run stores: target, dataset version + checksum, split strategy, fold
structure, transform, seed, library versions — alongside the numbers.

## Headline metrics (`evaluation/metrics.py`)

Computed in **original target units** on pooled out-of-fold predictions:

- `mae`, `rmse`, `median_absolute_error` — error magnitudes;
- `r2` — **undefined (null) for constant targets**, never faked as 0 or 1;
- `spearman` — rank correlation (null when undefined/constant);
- `bias` — mean(pred − true): systematic over/under-prediction;
- `n` — always reported.

Per-fold metrics are aggregated as mean ± std across folds
(`fold_summary`); the pooled OOF metrics are the primary selection basis.

## Breakdowns

- **Per cluster / per publication** metrics (`per_cluster`,
  `per_publication` in run metrics): exposes whether performance is one
  lucky protein family or one easy lab. Groups with tiny n are still
  listed with their n — small-group metrics are flagged by their counts,
  not hidden.
- **Residual analysis**: mean/std/quantiles/skewness of (observed −
  predicted) plus bias by predicted-value decile — catches systematic
  miscalibration at the extremes even when MAE looks fine.
- **Conformal coverage by cluster** (docs §11): where the interval fails.

## Plots (per completed run, in the run artifact directory)

- `predicted_vs_observed.png` (with perfect-prediction diagonal),
- `residuals_vs_predicted.png`,
- `residual_histogram.png`.

Paths are recorded in run metrics (`plots`); rendering failures degrade
to an empty list, never a failed run.

## Reporting rules

1. Always quote strategy + n alongside any metric ("sequence-cluster CV,
   5 folds, 32 aggregated observations / 16 proteins"). Random-split
   numbers must be labelled diagnostic.
2. Compare against `dummy_mean`/`dummy_median` from the same run batch —
   a model that cannot beat the mean has learned nothing transferable.
3. Locked-test metrics (when evaluated) are post-hoc records; selection
   never used them (docs §08).
4. Synthetic-data runs are flagged (`is_synthetic`) and are pipeline
   proofs, not scientific results.
