# Scoring and progress measurement

`research/scoring.py` computes indicators from database rows and Phase 3
artifacts only — LLMs never grade their own research:

- **Evidence**: candidates by status, verified/rejected/contradictory counts,
  pending-review count, applied experiments, new publications linked,
  experiment unit/publication/conditions percentages, totals.
- **Datasets**: latest version per target (status, observations, proteins,
  publications, clusters, embedding coverage).
- **Predictive**: champion per target with OOF RMSE/MAE/R²/Spearman and
  conformal half-width from the stored manifest.

`scorecard(before, after)` classifies each area separately —
`evidence`, `dataset_quality`, `prediction_quality`, `uncertainty` —
as improved/unchanged/degraded(/reduced/increased), plus raw deltas. There is
deliberately **no aggregate percentage**: an improvement in one area must not
hide a degradation in another. More contradictions surfaced counts as
evidence improved (knowledge gained), not as failure.
