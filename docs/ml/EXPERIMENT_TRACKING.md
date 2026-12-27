# Experiment Tracking and Comparison (Sprint 5F)

## Unified experiment manifest

`PredictionService.experiment_manifest(run_id)` seals one document per
training run: experiment id, git commit, dataset id/version/checksum +
full dataset manifest, target + canonical unit, feature configuration +
schema, model key/revision context, hyperparameters, split strategy,
seed, hardware snapshot, software versions, metrics (OOF, CV summary,
uncertainty), artifact paths/checksums, warnings, failure reason when
failed — integrity-sealed with a canonical SHA-256 (`manifest_sha256`).
Failed runs keep manifests; nothing is ever deleted for being
unfavourable.

Access: `enzyme-x experiments show <run_id>`,
`GET /api/v1/prediction/experiments/{run_id}`.

## Comparison engine (§28)

`compare_runs(a, b)` (CLI `experiments compare` /
`prediction compare`; API `POST /api/v1/prediction/comparisons`)
checks protocol equivalence across: dataset id, dataset version,
dataset checksum, target, canonical unit, split strategy, feature
configuration, row population. Output: per-field a/b/equal checks,
`comparable` verdict, and `champion_promotion_allowed` — **false unless
the protocols are equivalent**. Hyperparameters and seeds may differ
freely; protocols may not. This binds champion promotion to like-for-like
evidence instead of leaderboard ordering across incomparable runs.

## Replay

`enzyme-x experiments replay <run_id>` re-executes the recorded
configuration on the recorded dataset version — and **refuses** when
the dataset checksum has moved, because retraining on different data
while claiming replay would forge reproducibility evidence.

## Registry views

- `enzyme-x experiments list [--target X]` / `GET /prediction/experiments`
- Dashboard "Prediction experiments" panel (Models & HPC view) reads the
  same registry, labelling metrics as computational OOF evaluations.
