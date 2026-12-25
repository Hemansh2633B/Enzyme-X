# Models & pipelines — compared on equal, leakage-safe footing

## Catalog (`models/catalog.py`)

| Key | Model | Notes |
|---|---|---|
| `dummy_mean` / `dummy_median` | DummyRegressor | mandatory baselines — every learned model must beat these |
| `ridge` | Ridge (α=1.0) | scaled linear baseline |
| `elastic_net` | ElasticNet (α=0.05, l1=0.5) | sparse linear |
| `random_forest` | RandomForest (300 trees, leaf≥2) | per-tree spread available for uncertainty |
| `extra_trees` | ExtraTrees (300 trees, leaf≥2) | |
| `svr` | SVR RBF (C=1, ε=0.1) | needs scaling; small-n friendly |
| `hist_gradient_boosting` | HistGB (300 iters, lr 0.06) | strong tabular default |
| `catboost` | CatBoost (optional `modeling` extra) | skipped-with-reason when absent |
| `xgboost` | XGBoost (optional `modeling` extra) | skipped-with-reason when absent |
| `gaussian_process` | GP RBF+WhiteKernel | O(n³); fine at PAZy scale, watch large n |

Default hyperparameters are fixed in the catalog (no per-target tuning
search in Phase 3 — that would be another leakage/selection-bias surface;
refinement happens by explicit new runs, docs §13). Missing optional
libraries are reported in `skipped_models`, never silently substituted.

## Fold-safe pipelines (`models/pipelines.py`)

Every fit is `ColumnTransformer → estimator` inside an sklearn Pipeline:

- numeric: median imputation (+ `StandardScaler` for linear/SVR/GP);
- embedding block: same, plus optional **PCA** for non-tree models when
  dim > 32 — components capped at `min(32, dim, n_train_fold − 1)` so PCA
  is always fittable and fit on the fold only;
- categorical: constant `"missing"` imputation + one-hot
  (`handle_unknown="ignore"` — unseen assay methods at prediction time
  encode as all-zero, not an exception);
- tree/boosting models skip scaling (and PCA by default).

The pipeline *factory* receives the fold's training size and is called
fresh per fold (`models/training.py`), so no statistic can leak across
the split. A final pipeline refit on all working rows is pickled as the
run artifact.

## Target transforms

`--transform identity|log1p` (log1p only where the target registry
permits it — concentration targets). Implemented as
`TransformedTargetRegressor`; metrics are always reported in original
units after inverse transformation. log1p requires target > −1;
otherwise the run is `not_eligible` with that reason.

## Training loop

`run_cross_validation` produces out-of-fold (OOF) predictions for every
working row, per-fold metrics, and passes groups through for per-cluster /
per-publication breakdowns (docs §10). Failures are caught per run and
persisted as `status=failed` with the error — a crashed CatBoost version
skew remains visible in the registry instead of vanishing.
