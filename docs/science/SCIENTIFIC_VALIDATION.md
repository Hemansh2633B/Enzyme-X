# Scientific Validation

## Governance invariants (enforced in code, not just prose)

- Evidence classes EXPERIMENTAL / LITERATURE / COMPUTATIONAL /
  HYPOTHESIS / SYNTHETIC stay separate in DB, API, training pools and
  reports. Predictions never become labels; unlabeled ≠ negative;
  missing ≠ fabricated/zero.
- Binding predictions ≠ polymer degradation; structure confidence ≠
  catalytic confidence; uncertainty is reported, with applicability-domain
  checks, never hidden.
- Conflicting literature/annotation values are kept traceable
  (`AnnotationConflict`, provenance tables) instead of overwritten.

## Evaluation protocol (existing machinery, extended Phase 5)

- Targets are formally registered (`pet_mass_loss`, `tpa_release`,
  `mhet_release`) with eligibility by substrate + polymer material +
  convertible unit; ambiguous endpoints (TPA+MHET) are rejected.
- Splits: publication-aware, sequence-cluster-aware, chronological.
  Replicates aggregate to one observation with provenance.
- Metrics: MAE, RMSE, R², Spearman, bias, residual analysis,
  per-publication/per-cluster breakdowns, conformal intervals.
- Feature ablations A–H (conditions/descriptors/embedding/structure)
  under identical dataset versions and splits.
- Catalogue now also includes Bayesian Ridge, MLP, and a cross-family
  voting ensemble; hyperparameter trials are recorded and confined to
  training data (locked test set is never searched against).

## What is NOT yet validated

- No real-data benchmark numbers exist until the Phase 2 download runs
  (network blocker, documented — not estimated).
- Synthetic/fixture results (tests, HPC benchmarks, e2e demo) validate
  software behaviour only and are labelled SYNTHETIC wherever they appear.
- Model promotion requires the comparison protocol in
  `docs/models/MODEL_COMPARISON.md` on a GPU host.
