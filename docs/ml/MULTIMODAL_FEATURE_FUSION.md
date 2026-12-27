# Multimodal Feature Fusion (Sprint 5, §19)

## Registered configurations

`enzyme_x.prediction.features.groups` now carries the 13 §19 fusion
questions as first-class configuration ids (`cfg_*`), alongside the
legacy A–H ids. Each configuration records its blocks, required vs
optional blocks, embedding-model dependency, missing-value policy
(fold-local median imputation; absent blocks reported, never
zero-filled) and preprocessing note (scaling/PCA/selection are
fold-local, always).

| Configuration | Blocks |
|---|---|
| `cfg_descriptors_only` | descriptors |
| `cfg_esm2_only` / `cfg_esmc_only` / `cfg_esm3_only` / `cfg_prott5_only` / `cfg_saprot_only` | embedding (checkpoint family enforced) |
| `cfg_structure_only` | structure |
| `cfg_conditions_only` | conditions |
| `cfg_sequence_descriptors` | embedding + descriptors |
| `cfg_sequence_structure` | embedding + structure |
| `cfg_sequence_conditions` | embedding + conditions |
| `cfg_sequence_structure_conditions` | embedding + structure + conditions |
| `cfg_full_multimodal` | all four blocks |

## Availability honesty

`describe_configuration(config_id, rows, embedding_model_name)` reports
per-block coverage, embedding dimension, and whether the configuration
is satisfiable **without mixing embedding spaces**: an ESMC
configuration on an ESM-2 dataset is unavailable with the reason stated,
not silently satisfied by whatever vectors exist. Not every configuration
is trained when availability is insufficient — that is a finding, not a
failure to hide.

## High-dimensional handling

Embedding blocks (hundreds–thousands of dims) are handled inside the
pipeline: standardisation, optional fold-local PCA
(`safe_pca_components` bounds components by training-fold size), then
the estimator. Kernel/GP methods additionally benefit from the PCA path
for linear/kernel families. Embedding *generation* is cached freely
(it is label-independent); every label-dependent transform is fold-local.

## Feature provenance

Conditions come from the exp-conditions-v2 schema (temperature, pH,
duration, enzyme/substrate loading, crystallinity… — no target leakage
by construction; the leakage audit double-checks column names).
Structural features are the versioned per-structure descriptors with
pLDDT/B-factor namespaces kept apart (../protein-intelligence/STRUCTURAL_FEATURES.md).
