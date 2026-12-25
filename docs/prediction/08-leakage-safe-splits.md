# Leakage-safe splits — the part that makes metrics believable

Random row splits leak in enzyme data: the same protein (or a 99%-identical
variant) appearing in train and test lets a model memorize identity
instead of learning chemistry. Phase 3 therefore evaluates with
**grouped** strategies and treats random splits as diagnostics only.

## Sequence clustering (`splits/clustering.py`)

Included proteins are clustered before splitting:

1. **MMseqs2** `easy-cluster` when a binary is configured
   (`ENZYME_X_PREDICTION_MMSEQ2_PATH` or on PATH), `--min-seq-id` =
   threshold (default 0.9), coverage `-c 0.8`.
2. **Greedy fallback** (deterministic): proteins in sorted order join the
   first representative whose similarity ≥ threshold — exact match →
   k-mer Jaccard prefilter → global-alignment identity (Biopython) when
   available. The similarity method per assignment is recorded in the
   dataset manifest.

Two sequences at ≥90% identity share a cluster and can never be separated
by a cluster-aware split. The cluster key (representative protein id) is
stored on every observation.

## Strategies (`splits/strategies.py`)

| Strategy | Group key | Generalization it estimates |
|---|---|---|
| `sequence_cluster` (default) | sequence cluster | novel-sequence generalization |
| `publication` | publication id | unseen-study generalization |
| `combined_strict` | connected components over cluster ∪ publication | both at once (strictest; may be inestimable on small data — reported, not relaxed) |
| `random` | row | **diagnostic only** — cannot become a champion; never headline evidence |

CV is `GroupKFold` (deterministic); folds auto-reduce to the number of
groups with a recorded adjustment. If <2 independent groups exist, CV is
honestly `not estimable`.

## Locked test set

`--locked-test-fraction 0.25` carves a group-aware holdout **before**
training. No fitting, preprocessing, or hyperparameter selection touches
it. `--evaluate-locked-test` scores it once after training for the record
(`locked_test.used_for_selection` is always `False`); champion selection
uses out-of-fold CV metrics exclusively. Locked-test scores are reported
beside — never instead of — CV metrics, with dataset size and validation
methodology attached.

## Preprocessing inside folds

Imputers, scalers, one-hot encoders and PCA are pipeline steps fit per
training fold (§09). Fitting any of them on the full dataset before
splitting would leak test-distribution information; the training loop
makes that impossible by construction (factory called per fold).
