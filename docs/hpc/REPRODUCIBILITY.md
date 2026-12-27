# Reproducibility

Every research operation should emit a sealed manifest
(`enzyme_x.hpc.manifest`): experiment id, operation, git commit, software
versions (python/numpy/sklearn/torch/transformers as applicable), config,
dataset identity + checksum, model cards (id + resolved revision when
known), seed, discovered hardware, start/end timestamps, runtime, output
references, metrics, warnings and failures. `manifest_sha256` seals the
payload; example: `hpc/manifests/example-manifest.json`.

Rules:

- **Never delete failed experiments.** Failures are first-class manifest
  content; the DB likewise keeps failed ingestion/validation records.
- **Exact replay** is supported where resources remain available: same
  git commit + dataset checksum + model revision + seed + config.
  Unpinned `latest` revisions are recorded as resolved at run time.
- **Caches are content-addressed** (sequence SHA-256 × model id/revision ×
  tokenizer revision × config) with atomic writes and checksum
  verification before reuse (Phase 2 store; Phase 7 shard worker mirrors
  the same contract for artifacts).
- **Splits are part of provenance:** publication-/cluster-/time-aware
  splits are recorded with the dataset build (Phase 3 builder persists
  eligibility + reasons). Hyperparameter search records every trial and
  must never touch the locked test set.
- Existing reproducibility bundles (`reproducibility/bundle.py`) remain
  the vehicle for dataset-level replay; HPC manifests complement them
  with hardware/runtime identity.
