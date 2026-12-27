# Model Comparison (ML view)

Live comparison machinery (this page is the map; numbers live in run
artifacts, never in prose):

- `enzyme-x prediction benchmark --target X` — every available
  single-target catalogue model under identical grouped splits for a
  target dataset; sorted by OOF MAE with failures recorded, counts
  attached.
- `scripts/multimodal_ablation.py` / `prediction ablation` — feature-block
  and representation ablations under identical splits
  (`docs/science/FEATURE_ABLATION.md`).
- `enzyme-x experiments compare A B` — equivalence-checked two-run
  comparison; champion promotion requires equivalence
  (`EXPERIMENT_TRACKING.md`).
- `enzyme-x prediction optimize --model M` — Optuna selection per model
  (selection statistics, not performance estimates;
  `HYPERPARAMETER_OPTIMISATION.md`).

Reporting standards for any future published comparison: MAE/RMSE/R²/
Spearman/bias, interval coverage+width, per-cluster and
per-publication metrics, n observations/proteins/publications, split
protocol, dataset checksum, seeds — and uncertainty intervals computed
with group-appropriate resampling. Overlapping-interval eyeballing is
not significance testing.

**Current state:** no real-data comparison exists (corpus empty; gates
intact). All comparison paths are verified on synthetic plumbing data
and labelled as such.
