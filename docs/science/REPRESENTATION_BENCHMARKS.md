# Representation Benchmarks — protocol and current status

**Status: protocol ready, no benchmark results exist yet.** Enzyme-X has
no eligible experimental dataset of sufficient size in this deployment
(Sprint 1 audit: all targets `not_eligible`), and the development sandbox
has no GPU or ML packages. Publishing encoder rankings under those
conditions would be fabrication; this document defines exactly how a real
benchmark will be run when the prerequisites exist.

## Protocol (pre-registered here)

1. **Data**: build target datasets with the existing builder; Sprint 1
   eligibility gates (≥30 observations, ≥10 proteins, ≥3 publications,
   ≥3 sequence clusters) are never relaxed to manufacture a benchmark.
2. **Identical splits**: sequence-cluster GroupKFold (primary) and
   leave-one-publication-out (secondary) — the same split objects for every
   encoder, mirroring `scripts/baseline_evaluation.py`.
3. **Encoders compared** (same proteins, same pooling policy): sequence
   descriptors only; ESM-2 650M; ProtT5; SaProt (with 3Di tokens);
   ESMC-300M/600M (/6B if provisioned); BioNeMo NIM embeddings (only if a
   deployment exists — labelled provider-space, never pooled with local
   spaces). Layer/pooling ablations are separate, labelled experiments,
   not silent variations.
4. **Models**: dummy-mean, Ridge, RandomForest (+ CatBoost/XGBoost when
   installed), identical hyperparameters across encoders.
5. **Metrics**: MAE/RMSE on out-of-fold predictions overall *and per
   target*; Spearman where defined; cluster-bootstrapped intervals.
   Report raw n per target next to every number.
6. **Ablations**: feature-block fusion via `fuse_groups(...,
   "concat_with_manifest")` with the manifest stored in the report
   (`scripts/multimodal_ablation.py`).
7. **Provenance**: checkpoint id + revision, layer, pooling, windowing,
   precision, device, software versions, dataset manifest checksums —
   all already persisted by the embedding service.

## Harness

- `scripts/multimodal_ablation.py` implements steps 1–6 for whichever
  blocks are actually present in a built dataset (conditions, descriptors,
  embeddings, structural). Blocks that don't exist are reported as
  unavailable with reasons — never zero-filled.
- Pure-function unit tests pin identical-split behaviour and the
  insufficient-data path.

## Current honest result (2026-12-27)

Running the harness against this deployment's (empty) database yields, for
every target (`pet_mass_loss`, `tpa_release`, `mhet_release`):
`not_eligible` with the Sprint 1 gate counts unmet. That is the complete
and correct output. The first real benchmark requires (a) the PAZy corpus
bulk-loaded in an environment that can reach it, and (b) `esm`/torch
provisioned (GPU preferred) to generate ESMC embeddings for the benchmark
proteins. Until then, encoder choice in Enzyme-X rests on upstream
literature — labelled as such in FOUNDATION_MODEL_COMPARISON.md — not on
local measurement.
