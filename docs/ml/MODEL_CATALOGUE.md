# Model Catalogue

`enzyme_x.prediction.models.catalog` — every estimator is created fresh
per fold by `create_estimator(model_key, seed)` so preprocessing is
always fit inside the training fold. Optional libraries
(CatBoost/XGBoost) are imported only when requested; absence is reported
as `optional_dependency_missing` in benchmark runs, never substituted.

| Key | Family | Notes |
|---|---|---|
| `dummy_mean`, `dummy_median` | baseline | Sanity floors every real model must beat |
| `ridge` | linear | L2-regularized; the small-data workhorse |
| `elastic_net` | linear | L1+L2 |
| `huber` | linear | Robust loss (outlier-resistant assays) — Sprint 5 |
| `bayesian_ridge` | linear | Evidence-based regularization; probabilistic baseline |
| `svr` | kernel | RBF epsilon-SVR; poor beyond a few thousand rows |
| `kernel_ridge` | kernel | RBF kernel ridge — Sprint 5 |
| `random_forest`, `extra_trees` | tree ensemble | Bagged trees; ensemble spread available |
| `hist_gradient_boosting` | boosting | sklearn-native HistGB |
| `catboost`, `xgboost` | boosting | Optional `modeling` extra |
| `gaussian_process` | GP | RBF + white-noise; O(n³), small-n only |
| `gaussian_process_matern` | GP | Matern-2.5 kernel — Sprint 5; posterior variance is model-based uncertainty (still needs calibration) |
| `mlp_regressor` | neural | sklearn MLP on frozen representations; early stopping on internal validation split only |
| `voting_ensemble` | ensemble | Soft voting across families |
| `stacking_ensemble` | ensemble | Ridge meta-learner over OOF predictions, learned inside the training fold — Sprint 5 |
| `blending_ensemble` | ensemble | Non-negative OOF-weighted blend (NNLS); weights from training-fold OOF only — Sprint 5 |
| `multi_task_heads` | multi-task | Container, not single-target (MULTI_TASK_LEARNING.md) |

Gaussian-process guidance: exact GP is used only with the pipeline's
fold-local PCA path (embedding blocks are projected before the GP sees
them when the fold is small), keeping dimensionality sane; sparse GP
approximations are not implemented because no dataset yet justifies
them — revisit when n grows.

Ensemble governance: weights are always estimated without touching
locked test data; `benchmark_models` records per-family results so
"more models" is never assumed to mean "better ensemble" — the blend's
own OOF diagnostics (`oof_blend_diagnostics`) must beat its members.
