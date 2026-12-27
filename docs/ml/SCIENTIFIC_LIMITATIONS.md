# Scientific Limitations (ML, Sprint 5)

Companion to `docs/science/SCIENTIFIC_LIMITATIONS.md` (foundation-model
and evidence-class limits) and `docs/science/LIMITATIONS.md`
(project-wide). ML-specific limits that must travel with results:

## Data limits dominate

- The eligible experimental corpus in this deployment is empty; every
  Sprint 5 component is therefore verified on synthetic plumbing data
  only. No model ranking, hyperparameter conclusion, calibration claim
  or ablation result exists for real PETase data yet.
- Independent units are proteins/publications/clusters, not assay rows.
  Effective sample sizes are far smaller than row counts suggest;
  grouped validation and honest estimability reporting exist precisely
  because of this.

## Statistical limits

- Tuning on grouped CV (even Optuna with pruning) optimistically biases
  performance estimates; nested evaluation mitigates but needs ≥6
  independent groups and still estimates with wide uncertainty at Enzyme-X scales.
- Conformal intervals: OOF-residual calibration is approximate under
  grouping (audited in UNCERTAINTY_AND_CALIBRATION.md); group-disjoint
  calibration assumes exchangeable groups; neither guarantees
  conditional coverage per cluster/publication.
- GP posterior variance is model-based, not calibrated by construction.
- Ensemble disagreement measures sensitivity, not correctness.

## Structural limits

- No fine-tuned foundation models: representations are frozen; small-n
  fine-tuning would memorize. Representation quality for these targets
  is unmeasured locally (protocol in REPRESENTATION_BENCHMARKS.md).
- Multi-task heads share only the input representation; whether joint
  modelling helps is unknown until multi-endpoint eligible data exists.
- Chronological evaluation depends on `publication_year` coverage in
  PAZy; unknown-year rows are excluded, shrinking effective data further.

## Optimisation limits

Hyperparameter search spaces are deliberately small; optima found are
selection artifacts until nested/external evaluation confirms them.
Champion promotion is protocol-bound by construction — a model that
wins under a different protocol has won nothing comparable.

## What would retire these limitations

Bulk-loaded PAZy corpus passing Sprint 1 gates; provisioned embedding
generation (GPU host); then REPRESENTATION/ablation/benchmark runs
under the registered protocols with group-bootstrapped uncertainty.
Until then, Enzyme-X ML claims are limited to software correctness.
