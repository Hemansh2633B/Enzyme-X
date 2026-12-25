# Troubleshooting — Phase 3

**`optional model 'catboost' is not installed`** — CatBoost/XGBoost are
the optional `modeling` extra: `uv sync --extra modeling`. Runs request
them explicitly by key; absence is recorded under `skipped_models`, never
silently replaced.

**Dataset `not_eligible` with all gates failing** — usually no PAZy import
yet on this machine. Run `enzyme-x prediction data import-pazy`, then
`prediction audit`, then rebuild. The gate reasons state the exact
shortfall (observations/proteins/publications/clusters).

**Configuration skipped: `embedding_coverage_0.00_below_gate`** —
configs C/F/G/H need cached Phase 2 embeddings on ≥90% of rows. Generate
them first (`enzyme-x embeddings generate --protein …` or batch flags),
then rebuild the dataset with `--embedding-model <model_name>`. The
builder intentionally never runs a transformer itself.

**CV `not estimable`** — fewer than 2 independent groups under the chosen
strategy (e.g. combined-strict linking everything through shared
publications). This is a property of the dataset, reported honestly;
use `sequence_cluster` or `publication` strategy, or gather more
independent studies.

**`log1p` refused / not_eligible** — the target registry does not permit
log1p for that target, or values ≤ −1 exist. Use `--transform identity`.

**Prediction domain = `insufficient_data`** — the protein lacks stored
descriptors/embedding/structure and few conditions were supplied. Run
Phase 2 `proteins analyze` / `embeddings generate` for the protein, or
accept the low-confidence flag. The prediction is still returned with its
interval; the status tells you how little to trust it.

**`features_outside_training_range` / `embedding_distance_above_training_p99`**
— genuine extrapolation. Confirm experimentally at the nearest in-domain
conditions before interpreting.

**Sklearn `Skipping features without any observed values` warnings** —
a feature column is entirely missing in a training fold. Harmless (the
imputer drops it for that fold); persistent occurrences mean a condition
was never reported in the source data — see `prediction audit`.

**Model artifact missing / checksum changed** — artifacts live under
`derived/prediction/runs/…`; check `ENZYME_X_DATA_DIR` points at the same
data dir used for training, and that nothing rewrote `model.pkl`
(migrations of the data dir must move DB + artifacts together).

**Alembic heads mismatch on an existing Phase 2 database** — run
`enzyme-x init` (or `alembic upgrade head`) to apply `3ec3d483934f`;
Phase 3 tables are additive only.

**Slow training with embeddings** — 1280-dim ESM-2 vectors × many configs
× folds is the main cost. Prefer PCA-eligible linear/SVR models for
screening, reduce `--configs/--models` for iteration, and keep the full
grid for final comparisons. Everything is CPU-only by design.
