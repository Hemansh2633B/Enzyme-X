# HPC Architecture

## Principle: artifact-based execution, database as source of truth

HPC workers never write directly to the central (SQLite-origin) database.
Each worker consumes a JSONL shard manifest and produces immutable,
checksummed artifacts plus a run manifest. A single centralised ingestion
step validates checksums and imports into Enzyme-X's relational DB, which
remains the source of truth after ingestion.

## Layers

```
┌─────────────────────────────── operators / schedulers ───────────────────────────────┐
│  local shell · Slurm (sbatch arrays) · Snakemake (--executor slurm) · Apptainer λ    │
└────────────────────────────────────────────────────────────────────────────────────┘
        │  hpc/configs/*.yaml  (cpu | single_gpu | multi_gpu | multi_node)
        ▼
┌─ src/enzyme_x/hpc/ ────────────────────────────────────────────────────────────────┐
│  hardware.py   runtime discovery (CPU/RAM/disk/GPU/schedulers/tools) — no hardcoding│
│  planning.py   residue-budget batches + LPT sharding across workers                 │
│  worker.py     batched embedding shards: atomic .npy, SHA-256, resume, manifests    │
│  manifest.py   sealed experiment manifests (git/Python/models/data/hardware)        │
└────────────────────────────────────────────────────────────────────────────────────┘
        │  per-shard dirs: *.npy + manifest.jsonl + summary.json
        ▼
┌─ src/enzyme_x/ (existing platform, preserved) ─────────────────────────────────────┐
│  protein_intelligence (ESM-2/ProtT5/SaProt/ESMC adapters, structures, Boltz-2)      │
│  model_zoo (registry/probes) · prediction · active_learning · datasets · services  │
└────────────────────────────────────────────────────────────────────────────────────┘
```

## Parallelism model

- **Embeddings:** sequences are length-bucketed into batches under a residue
  budget, then whole batches are load-balanced (LPT) across worker
  processes — one controlled adapter instance per process, intended as one
  worker per GPU. Sequences are never split across workers.
- **Training/search:** independent model families, feature configurations,
  CV folds, seeds and search trials run as separate tasks with bounded
  parallelism orchestrated by the scheduler; nested oversubscription is
  avoided by plan (see `hpc/configs/multi_gpu.yaml`: `n_jobs: 1` per trial).
- **DDP** is not used for embedding generation (sharding is embarrassingly
  parallel); it is only justified for fine-tuning workloads that do not yet
  exist in this project.

## Resume & integrity

- Artifacts are written atomically (temp file + rename) and verified by
  SHA-256 before an item is marked complete.
- Re-runs reuse only artifacts whose checksum matches the prior shard
  manifest; corrupt/partial artifacts are recomputed (unit-tested).
- Cache identity for the DB-backed path remains
  `(sequence SHA-256, model id, resolved revision, tokenizer revision,
  config)` — embedding spaces of different checkpoints are never mixed.

## BioNeMo integration path (documented, not implemented)

NVIDIA BioNeMo NIMs (OpenFold3/Boltz-2/MSA-search, ProteinMPNN, RFdiffusion)
are treated as a future deployment option behind the same worker/manifest
contract: HTTP endpoint + model-version detection + health check + timeouts
+ retries + output verification, configuration via environment only (no
hardcoded endpoints or credentials). No BioNeMo code is shipped because no
endpoint/licence was available to verify in this environment; see
`MODEL_LICENSING_REGISTER.md`. This is a deliberate non-integration, not a
placeholder.
