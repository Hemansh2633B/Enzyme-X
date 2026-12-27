# Execution Guide

## 0. Prerequisites

```bash
uv sync --extra prediction          # core + sklearn stack
uv sync --extra protein             # only for real ESM-2/ProtT5/SaProt runs
```

Heavyweight frameworks stay optional extras; the core package (and CI)
never downloads model weights.

## 1. Data (Phase 1/2)

```bash
# On a networked host (pazy.eu must be reachable):
enzyme-x datasets import-pazy-assays --download
enzyme-x datasets audit            # polymer-eligible counts + missingness
```

Pre-Phase-1 datasets must be re-imported (the old parser dropped
official-format measurements). Originals are preserved; re-import is
idempotent by `(source, source_record_id)`.

## 2. Embeddings — service path (DB-backed, existing API preserved)

```bash
enzyme-x embeddings generate --model esm2-650m --ids ...   # existing CLI
enzyme-x embeddings models                                  # registry view
```

## 3. Embeddings — HPC shard path (new)

```bash
# JSONL input: {"id": ..., "sequence": ...} per line
PYTHONPATH=src python3 -m enzyme_x.hpc.worker \
  --input sequences.jsonl --model esm2-650m \
  --out derived/shards/run-001 --workers 4 \
  --max-residues-per-batch 16384 --max-batch-size 32
```

Outputs per shard: `*.npy` artifacts (SHA-256 named), `manifest.jsonl`,
`summary.json`; plus `combined-summary.json` at the root. Re-running the
same command resumes (valid artifacts reused, corrupt ones recomputed).
Ingest validated artifacts centrally afterwards — workers never write the DB.

## 4. Training / search

```bash
enzyme-x prediction ...   # existing CLI roads (feature groups A-H)
```

Hyperparameter search (`prediction/models/search.py`) runs on training
data only; record the returned trial history in the experiment manifest.

## 5. Manifests

Wrap any run (script or worker) with
`enzyme_x.hpc.manifest.build_experiment_manifest` +
`seal_and_write_manifest` (see `scripts/end_to_end_example.py` and the
example in `hpc/manifests/example-manifest.json`). Keep failed runs.

## 6. End-to-end demonstration (synthetic)

```bash
PYTHONPATH=src python3 scripts/end_to_end_example.py
```

Explicitly SYNTHETIC: seeded random sequences + fixture embeddings.
Use it to verify plumbing on a new host, never as scientific evidence.
