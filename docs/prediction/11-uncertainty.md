# Uncertainty — conformal intervals first, ensemble spread second

Point predictions without intervals invite overconfidence. Phase 3 ships
two complementary, clearly labelled uncertainty sources
(`enzyme_x.prediction.uncertainty.conformal`).

## Split-conformal interval (primary)

- Calibrated on **out-of-fold absolute residuals** of the training run.
- Finite-sample-corrected quantile:
  `level = ceil((n+1)(1−α)) / n` (α=0.1 default → 90% interval), method
  `higher`.
- Stored in the run (`uncertainty_summary.conformal`) and copied into the
  registered model manifest; served predictions return
  `[pred − q, pred + q]` with `alpha`, `half_width` and method.
- Guarantees are **marginal** (over exchangeable draws), not conditional
  per protein/publication. Per-cluster empirical coverage is stored
  (`coverage_by_cluster`) so users can see where coverage degrades —
  check it before quoting intervals for a new enzyme family.

## Ensemble spread (secondary, when available)

For fitted forests (RandomForest/ExtraTrees inside the pipeline), the
standard deviation of individual tree predictions is computed at predict
time (`ensemble_std`). It measures model variance, **not** calibrated
coverage — it is reported alongside the conformal interval, never instead
of it. Non-forest models return `null` here.

## Bootstrap (explicit opt-in)

`bootstrap_predictions` refits the pipeline on bootstrap resamples and
summarizes per-row spread. It is a library function, off by default,
because it multiplies training cost; screening many models × configs
with bootstraps is rarely the best use of compute.

## What uncertainty does not cover

Conformal intervals calibrated on literature data quantify *predictive*
uncertainty under similar conditions. They do not cover: wrong units in a
future assay report, a substrate class never seen in training, or
condition combinations far outside the applicability domain (docs §12 —
that is exactly what the domain status is for). A wide interval plus
`out_of_domain` should be read as "we don't know", which is the correct
scientific answer.
