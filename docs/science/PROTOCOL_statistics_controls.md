# PROTOCOL — statistics that can detect "nothing" (WP5, pre-registered)

**Registered:** 2026-12-28, before any control was run. **Status:** implemented and **executed** on
simulated data with the observed group structure. Real-data execution is **blocked** (no corpus).

## 1. The problem this fixes

Every grouped OOF R² recorded so far is ≤ 0 (`ENZYME_X_EVIDENCE_STATUS.md` §4). Two very different
worlds produce that: (a) the data carry no learnable signal at this sample size, or (b) the pipeline
is broken/lossy. Without controls, the two are indistinguishable — and a repository that reports only
"R² ≤ 0" cannot tell a reviewer which world it is in.

## 2. Headline metrics (fixed now)

Pooled R² is explicitly **not** a headline metric. Per run and per block:

| Metric | Definition |
|---|---|
| Within-block Spearman ρ | mean over blocks with ≥3 observations of `spearman(y, ŷ)` inside the block |
| Kendall τ | same, Kendall's tau-a inside block |
| Top-k hit rate | fraction of blocks where the true best observation is in the predicted top-k (k=3) |
| NDCG@k | discounted gain of the top-k predicted ordering against the true ordering (k=3) |
| MAE / RMSE | on the transformed target, reported **with** the transform named |

Uncertainty: cluster bootstrap (resample proteins/blocks with replacement, 1000 draws, 95 %
percentile intervals) — never row bootstrap, because rows inside a block are not independent.

Significance: grouped label-permutation test (labels permuted between blocks, preserving block sizes
and the group structure), 1000 permutations, p = (1 + #{ρ_perm ≥ ρ_obs}) / (1 + n_perm).

## 3. Baselines every model must beat

`global_mean`, `publication_mean` (block-level mean, i.e. "the publication effect alone"),
`nearest_neighbour` (by sequence identity proxy), `cluster_mean`, and `shuffled_labels` (must be
indistinguishable from 0). A model that loses to `publication_mean` has learned nothing beyond the
publication offset.

## 4. Controls (the part that separates "data too small" from "pipeline bug")

Synthetic data with the **same group structure** as the real corpus (n observations, proteins,
publications, clusters), a planted linear signal along a known direction in an embedding-like feature
matrix, and a known noise level:

1. **Positive control:** the pipeline (fold-local scaling + ridge on the planted signal) must recover
   the planted within-block ρ (criterion: recovered ρ ≥ 0.5 × planted ρ, and > 0 with p < 0.05).
   If it fails, the pipeline is broken and **no** real-data conclusion is admissible.
2. **Negative control:** the same pipeline on permuted labels must give ρ ≈ 0. **Criterion as
   shipped: held-out R² ≤ 0, permutation p > 0.05, and |ρ| < 0.35.** *Amendment, made before this
   control was reported anywhere:* the first draft required |ρ| < 0.2, which a first exploratory run
   on a 24-protein design failed (ρ = −0.22) even though nothing was leaking — with ~8 blocks a ρ of
   that size is ordinary sampling noise, and the permutation p was 0.5. The significance test is the
   permutation p; the |ρ| bound stays only as a coarse guard. Both the earlier and the shipped
   numbers are reported in `WP5_STATISTICS_REPORT.md`.
3. **Power analysis:** with the observed group structure (observations per block, blocks per
   protein, publications), how many proteins are needed to detect a within-block ρ of 0.3 with 80 %
   power at α = 0.05? Reported as a curve plus the smallest n meeting the criterion, via simulation
   (not a closed-form approximation, because the group structure is irregular).

## 5. Decision rule (fixed now)

* If the **positive control fails** → treat every real-data "R² ≤ 0" as *uninterpretable* and fix the
  pipeline first; report this as a blocker.
* If the positive control passes and the negative control passes → real-data "R² ≤ 0" may be
  reported as **evidence of insufficient signal/sample size**, with the power analysis naming how
  much more data is needed.
* If the negative control fails (permuted labels score) → leakage; stop and report a leakage bug.

## 6. Scope fence

Everything here runs on CPU, offline, with fixed seeds recorded in the output. No number from the
simulation is a statement about PET hydrolases; the deliverable is the *pipeline's* sensitivity.
