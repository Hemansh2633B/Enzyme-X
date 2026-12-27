# Regression Models

## Pipeline construction

`build_pipeline(model_key, …)` returns an unfitted leakage-safe pipeline:
ColumnTransformer (median-imputed numeric block with optional scaling
and fold-local PCA for embeddings; constant-imputed one-hot categorical
block) → estimator, optionally wrapped in a target transformer
(identity/log1p where the target permits). The factory receives the
fold's training size so PCA dimensionality is bounded per fold.

## Families in production use

- **Regularised linear** (Ridge, ElasticNet, Huber, BayesianRidge):
  default for small-n grouped data; BayesianRidge gives a probabilistic
  baseline with evidence-based regularization strength.
- **Kernel/GP** (SVR, KernelRidge, GP-RBF, GP-Matern): strong on frozen
  embeddings at small n; GP predictive variance feeds uncertainty
  reporting (calibrated, never taken at face value).
- **Tree ensembles/boosting** (RF, ExtraTrees, HistGB, CatBoost, XGBoost):
  capture interactions with conditions; forest member spread is a
  secondary uncertainty signal.
- **MLP** on frozen embeddings only, with internal-validation early
  stopping; justified only when eligible n is adequate — currently a
  catalogue option, not a default recommendation.
- **Ensembles**: voting (equal weights), stacking (meta-learner on
  fold-internal OOF), blending (NNLS weights on fold-internal OOF).
  Weights never see locked test data.

## What is deliberately absent

- No fine-tuning of foundation models on tiny label sets (millions of
  parameters against tens of independent proteins is not a method, it
  is memorization with extra steps).
- No deep-learning framework dependency in core: PyTorch training would
  enter via the `protein` extra as a new, separately-justified workload
  (see HPC MULTI_GPU_EXECUTION.md restraint note).
- No target merging across endpoints (MULTI_TASK_LEARNING.md).

## Selection discipline

Models are compared by `benchmark_models` / training runs under
identical grouped splits; the registry's champion selection additionally
requires protocol equivalence (§28 in EXPERIMENT_TRACKING.md). Training
score alone never promotes anything.
