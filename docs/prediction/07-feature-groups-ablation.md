# Feature groups A–H — ablation by design

Eight fixed configurations (`enzyme_x.prediction.features.groups`) turn
"which features matter?" into a controlled comparison instead of
post-hoc storytelling. Training runs iterate configurations × models;
every combination is retained.

| Config | Blocks | Question it answers |
|---|---|---|
| A_conditions_only | conditions | How far do assay conditions alone get? (non-sequence baseline) |
| B_descriptors_only | descriptors | Sequence physicochemistry without conditions |
| C_embedding_only | embedding | Frozen ESM-2 representation alone |
| D_structure_only | structure | Coverage/confidence descriptors alone |
| E_descriptors_conditions | descriptors + conditions | Classic QSAR-style model |
| F_embedding_conditions | embedding + conditions | PLM + assay context |
| G_embedding_descriptors_conditions | embedding + descriptors + conditions | Full sequence+context |
| H_all | everything incl. structure | All eligible features |

## Rules

- Configurations needing embeddings (`C`, `F`, `G`, `H`) are skipped with a
  recorded reason when embedding coverage < 90% — run `enzyme-x embeddings
  generate` (Phase 2) first, then rebuild the dataset with
  `--embedding-model`.
- Champion selection compares runs by out-of-fold CV metric under a
  leakage-safe strategy (docs §08/§13). The winning *configuration* is
  itself a finding: e.g. "A ≈ G" usually means sequence features add
  nothing beyond conditions on current data — report that rather than
  cherry-picking the largest R².
- Ablations are only comparable within the same dataset version, target,
  split strategy and transform. The run registry keys make that explicit.

## Example

```bash
enzyme-x prediction train --target tpa_release \
  --configs A_conditions_only,B_descriptors_only,C_embedding_only,E_descriptors_conditions,F_embedding_conditions,G_embedding_descriptors_conditions \
  --models ridge,random_forest,hist_gradient_boosting \
  --strategy sequence_cluster
```

Note D/H are included by default when no `--configs` filter is given;
structure columns are mostly missing on real data today and will usually
be dropped as all-NaN — which is itself informative about Phase 2
structure coverage for modelled proteins.
