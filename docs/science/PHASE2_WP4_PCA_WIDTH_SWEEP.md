# Phase 2 WP4 — synthetic PCA-width sensitivity

**Status:** offline synthetic control implemented and executed; **real-corpus representation
experiment `blocked`**.

**Date:** 2027-01-01 · **Branch:** `arena/70ab6e80-enzyme-x`

**Basis:** WP0 `1ff4426`, WP1 `46b7b63`, WP2 `c5d3776`, WP3 `29d463b`

**Locked test:** **not created and not evaluated**.

## What changed

`pca_width_sweep` in `src/enzyme_x/prediction/evaluation/controls.py` runs the same simulated
rows, group assignments, and seed at each requested width.  It evaluates a planted-signal positive
arm and a shuffled-label negative arm with the existing fold-local scaling/PCA + ridge pipeline.
`None` (the CLI spelling `raw`) means no PCA.  Requested PCA widths remain subject to the embedding
dimension and each training fold's size; they are not represented as real ESM-2 dimensions.

The standalone CLI is `scripts/pca_width_sweep.py`.  It creates no database, downloads no model,
and has no locked-test option.  Focused tests are in `tests/unit/test_pca_width_sweep.py`.

## Offline validation actually run

```bash
uv run pytest \
  tests/unit/test_pca_width_sweep.py tests/unit/test_wp5_controls.py \
  tests/unit/test_prediction_models.py tests/integration/test_evaluation_pipeline.py -q
# 41 passed in the focused audit

uv run ruff check \
  src/enzyme_x/prediction/evaluation/controls.py scripts/pca_width_sweep.py \
  tests/unit/test_pca_width_sweep.py
# All checks passed

uv run mypy \
  src/enzyme_x/prediction/evaluation/controls.py scripts/pca_width_sweep.py
# Success: no issues found in 2 source files
```

The original isolated WP3 probe recorded **26 passed, 7 skipped** (six missing-`torch` skips and
one missing-`transformers` skip). In the current CI-like dependency set, the same focused tests
also produce **26 passed, 7 skipped**, but all seven skips are missing `transformers` because
Torch is installed transitively. Neither result is a live ESM-2 inference pass; see
[`PHASE2_WP3_EMBEDDING_PINS.md`](PHASE2_WP3_EMBEDDING_PINS.md) for the original environment record.

## Synthetic experiment

Command (exit **0**):

```bash
uv run python scripts/pca_width_sweep.py \
  --widths 2,4,8,16,raw --embedding-dim 64 --proteins 41 --publications 31 \
  --blocks-per-protein 5 --seed 42 --n-seeds 2 --n-perm 50 \
  --out /tmp/phase2-wp4-pca-full.json
```

This is a simulated design with **205 observations**, 41 proteins, 31 publications, and 64
features—not a corpus, dataset version, or ESM-2 checkpoint.  Values below are means over the two
seeds; `raw` is the no-PCA arm.  Recovery and negative-control pass fractions use the existing WP5
criteria.

| Requested width | Positive mean within-block Spearman | Positive mean R² | Positive recovered | Negative mean R² | Negative passed |
|---|---:|---:|---:|---:|---:|
| 2 | 0.057636 | -0.018462 | 0/2 | -0.011375 | 2/2 |
| 4 | 0.069453 | -0.014416 | 0/2 | -0.018435 | 2/2 |
| 8 | 0.143451 | -0.043870 | 0/2 | -0.045085 | 2/2 |
| 16 | 0.094890 | -0.089593 | 0/2 | -0.051418 | 2/2 |
| raw | 0.072108 | -0.123179 | 0/2 | -0.223126 | 2/2 |

The positive arm did **not** satisfy the recovery criterion at any tested width.  One seed at width
8 had a permutation p-value of 0.019608, but the other did not and the aggregate recovery fraction
remained 0/2; this is not a claim of a validated width or of real representation quality.  The
negative control passed in both seeds at every width.  These results describe sensitivity of the
simulated pipeline only; they do not establish that PCA helps or hurts real embeddings.

The complete JSON, including both permutation p-value lists and MAE, is
`/tmp/phase2-wp4-pca-full.json` (SHA-256
`9e8f1a025048e8f34fde7c90f0b6cf8421dcf316810e1dabd6a92e30231bb8bd`).  It is an offline
execution artifact, not a versioned scientific dataset.

## Real-corpus blocker and non-claims

A separate OOF-only training probe against a fresh empty SQLite database exited **1** with
`sqlite3.OperationalError: no such table: prediction_targets`; the database file was **0 bytes**.
This is missing-schema evidence, not a successful corpus run. The recorded WP0–WP3 probes found no
real dataset version/checksum, publication-year coverage, pinned live ESM-2 inference, or embedding
coverage to use for this experiment; those are historical environment results, not a new corpus audit.

Therefore real-data PCA-width metrics, representation rankings, model metrics, and publication-year
coverage are **N/A**, not zero.  No gate was relaxed, no real dataset was rebuilt or exported, no
locked-test fraction was used, and the locked-test evaluation suite was not spent.  This report does
not change the evidence-status conclusions for real PET hydrolase prediction.
