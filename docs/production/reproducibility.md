# Reproducibility Framework

Phase 7 (§8). Every training run already records: dataset version +
checksum, feature configuration id, split strategy, hyperparameters, seed,
metrics and artifact SHA-256. Phase 7 adds exportable **research bundles**
and replay verification on top.

## Export a bundle

```bash
enzyme-x prediction runs                       # find a run id
enzyme-x prediction bundle <run_id> --out bundle.json
enzyme-x prediction replay-check <run_id>      # verify references still resolve
```

Bundle contents (`enzyme-x/research-bundle@1`): run config + metrics,
dataset manifest fields + checksum + (bounded) experiment id list,
registered-model lineage with artifact path/checksum, software
environment (Python/platform/package versions), and the training seed.
Model weights and sequences are **referenced, not embedded**.

## Replay semantics (honest)

- `replay-check` verifies: run exists, dataset version/counts/checksum
  match, model artifacts exist with matching SHA-256.
- Re-running training (`enzyme-x prediction train …`) with the recorded
  dataset/config/seed yields **numerically similar** results. Bit-exact
  replay is not guaranteed across NumPy/scikit-learn versions or hardware;
  bundles record package versions so drift is visible, not hidden.
- Dataset versions are immutable: replay always targets the recorded
  version, never "latest".

## Seeds and determinism

Splitting/training seeds come from `ENZYME_X_PREDICTION_RANDOM_SEED`
(default 42) and are stored per-run. Greedy clustering tie-breaks are
deterministic. PLM embedding generation is cached by
model+sequence-hash+dimension so replays reuse identical vectors.

## Data-side reproducibility

Evidence imports preserve raw files + SHA-256 + mapping + reviews;
promotions write `DatasetVersionChange` rows; graph sync is diff-based
and idempotent. `enzyme-x database integrity` audits the joins between
all of the above.
