# Uncertainty and Calibration (Sprint 5E, §22)

## Audit of the legacy method

The Phase 3 interval (`conformal_half_width`) calibrates a symmetric
half-width from out-of-fold absolute residuals with the standard
finite-sample correction. Sprint 5 audit finding, now recorded in the
method's own output (`validity_note`): **OOF residuals are not an
independent calibration sample.** Each residual comes from a model that
trained on other folds, and rows within a group are correlated, so the
textbook marginal-coverage guarantee does not transfer under group
shift. The interval remains a useful *comparative* width on identical
folds; unseen-group claims need the method below. The legacy method
name is retained for backward compatibility of stored runs.

## Methods

| Method | Calibration data | Claim |
|---|---|---|
| `group_disjoint_split_conformal` | entire held-out groups (clusters/publications) | marginal coverage over exchangeable groups — the right design for unseen-protein/study claims |
| `cross_conformal_leave_fold_out_oof` | OOF residuals excluding the point's fold | approximate; per-point widths |
| `split_conformal_oof_absolute_residuals` | pooled OOF residuals | approximate width; comparative use |
| ensemble spread | member disagreement (forests) / posterior std (GPs) | secondary signal, never a calibrated interval |

## Reporting (`coverage_report`)

Every interval ships with: empirical coverage overall, mean width,
per-cluster and per-publication coverage, and n. Conditional coverage
gaps (a group at 40% while overall reads 90%) are visible by design —
marginal coverage can hide exactly the subgroups a deployment cares
about. Under distribution shift (novel clusters), expect coverage
degradation; the applicability-domain status is the companion signal.

## Prediction output contract

Each served prediction carries: point estimate, canonical unit, model
id + revision, dataset version, interval + method (when supported),
applicability-domain status, warnings, feature coverage and provenance.
**High uncertainty means insufficient confidence — never high predicted
activity.** Intervals are symmetric absolute-residual style unless a
method states otherwise; quantile regression intervals are not
implemented (documented gap, revisited if data volume justifies).

## Access

`GET /api/v1/prediction/uncertainty/methods` (catalogue + validity
notes), `GET /api/v1/prediction/uncertainty/runs/{run_id}` (coverage
audit recomputed from stored OOF predictions), CLI
`prediction uncertainty-audit <run_id>`.
