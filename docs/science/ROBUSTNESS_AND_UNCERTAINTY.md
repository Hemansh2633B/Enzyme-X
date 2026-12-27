# Robustness and Uncertainty (Sprint 8)

Scope: what the recorded Kaggle `tpa_release` runs do and do not
establish about stability, uncertainty calibration, and failure
modes. Dataset/config/split for every number are stated inline.
Sources: Stage 4/6 session outputs transcribed in PR #21
(`docs/science/REAL_DATA_BASELINE.md`); row-level artifacts absent
from this repo (Evidence Status §1) — fold summaries below are the
retained aggregates only.

## 1. Fold-level instability (the dominant robustness finding)

`sequence_cluster`, `E_descriptors_conditions`, identity, seed 42:

| Model | OOF RMSE | OOF MAE | OOF R² | Spearman | Fold MAE mean±sd | Fold R² mean±sd |
|---|---|---|---|---|---|---|
| ridge | 58.10 | 19.14 | −78.73 | 0.302 | 19.05 ± 29.24 | −29,264 ± 63,821 |
| hist_gradient_boosting | 7.639 | 3.580 | −0.378 | 0.261 | 3.606 ± 1.99 | −132.98 ± 207.58 |

n=124 OOF rows (post locked-holdout). Read: ridge fold R² explodes on
individual folds (mean −29k) while its MAE is merely bad — squared
error is dominated by a few extreme errors/folds. HGB is far stabler
but still negative-R² in aggregate. **No model’s OOF estimate is
trustworthy as a point claim at this sample size**; fold distributions,
not pooled means, are the honest unit. Any rerun must report
per-fold metrics (the run registry stores them) and resist
mean-only summaries.

`combined_strict` pooled OOF (same config): ridge 24.88/11.83/−18.76,
HGB 7.288/4.111/−0.695, RF 6.267/2.660/−0.253 (RMSE/MAE/R²). RF’s
relative stability across splits is consistent with axis-aligned
trees bounding extrapolation — but R²<0 still means “worse than the
fold mean”, i.e. **no predictive skill demonstrated**. Positive
Spearman (~0.26–0.41) alongside negative R² indicates weak ordering
signal with bad scale/calibration; ranking claims would need a
ranking-specific grouped protocol, not R² rhetoric.

Likely drivers (hypotheses for forensics, not conclusions):
heavy-tailed target distribution (see
[TPA_DATASET_FORENSICS.md](TPA_DATASET_FORENSICS.md) §2.2), tiny
independent-group count (41 proteins, fewer clusters), and
cross-publication protocol heterogeneity absorbed as noise by
condition features.

## 2. Conformal uncertainty (retained example)

Ridge/`sequence_cluster` run `0c18f630…`: split-conformal on OOF
absolute residuals, α=0.1 → half-width **51.85** (units: canonical mM),
empirical coverage at the quantile 0.919, n_calibration=124. The
stored validity note is part of the result and is endorsed here:

> “OOF residuals are not an independent calibration sample;
> finite-sample marginal coverage is NOT guaranteed under group
> shift. Prefer group-disjoint calibration for unseen-group claims.”

A ±51.85 mM interval on a target whose OOF MAE is 19.14 (ridge) is
the model honestly reporting near-useless precision. Conformal
intervals from these runs must not be quoted as calibrated guarantees
for unseen proteins/publications. The `prediction uncertainty-audit`
command recomputes coverage diagnostics from a run’s stored OOF
predictions (run ids retained: ridge `0c18f630-48c3-…`, HGB
`990b5c8e-1072-…`) — execute it on the host holding the DB before any
uncertainty claim.

## 3. Locked test: reserved, never evaluated

Stage 4 runs reserved 15% group-aware locked test
(`locked_test_metrics: null` in every retained run;
`--evaluate-locked-test` defaults off). Status: **the locked set is
pristine and unevaluated**. Sprint 8 preserves that: selection among
representations (REPRESENTATION_EXPERIMENTS.md) happens on OOF only;
the locked set is spent exactly once, on a frozen protocol, and the
result reported regardless of sign. Note the locked fraction is
group-based: at 41 proteins it can sequester a disproportionate row
share (OOF n=124 of 190 implies ~66 locked rows in the
`sequence_cluster` rerun) — frozen-seed selection must be recorded
in the run manifest (it is: `split_summary.locked_test`).

## 4. Applicability domain / coverage

Domain references are computed per run (fold-safe) and stored in run
manifests, but AD coverage numbers were **not** in the transcribed
Stage 4/6 outputs. Status: unknown for historical runs; required
column in all future tables (protocol §7 in
REPRESENTATION_EXPERIMENTS.md). With 41 proteins, expect narrow AD
for embedding-space distances — another reason embedding-arm claims
need coverage-adjusted reporting, not just headline MAE.

## 5. Dead / noisy features observed

- `cond_dispersity_mw_mn`: no observed values in training folds
  (skipped by imputer with warnings). Carrying all-missing features
  into every run wastes variance budget; forensics completeness table
  decides keep/drop per dataset version (recorded, not silent).
- Unknown publication years (190/190): chronological robustness
  cannot be assessed; temporal drift is an unmeasured confound.
- Categorical conditions (`material_form`, `morphology`) were
  misclassified numeric until `3166e07` — all pre-fix runs failed and
  are retained; post-fix encoding is one-hot inside folds.

## 6. What would make results robust (checklist for reruns)

1. Row-level forensics first (target skew → pre-register log1p arm).
2. Publication-year recovery → chronological split as extra axis.
3. Repeated grouped evaluation with fold-level reporting + paired
   seed differences vs dummy baselines (component-level resampling
   for intervals; rows are not independent evidence).
4. Group-disjoint conformal calibration for any interval claim.
5. One-shot locked-test evaluation on the frozen winner only.
6. AD coverage reported alongside every metric.

Until 1–3 exist, the defensible robustness statement is the one in
the Evidence Status: **pipeline mechanisms verified; predictive
generalisability not demonstrated.**
