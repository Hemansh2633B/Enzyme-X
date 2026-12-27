# Scheduler Guide

Scheduler support is template-based and modular: `hpc/schedulers/` contains
`slurm/` (primary, common in academia) and `local/` (fallback). No scheduler
is assumed available — `discover_hardware()` reports what exists.

## Slurm

```bash
sbatch --array=0-3 hpc/schedulers/slurm/embeddings.sbatch
# environment: SEQ_FILE=sequences.jsonl MODEL=esm2-650m OUT_ROOT=derived/shards/run-001
```

Each array task runs one shard (`--workers 1`, one GPU via `--gres=gpu:1`).
Shard dirs are independent and resumable; submit the same array again to
resume after failures. Benchmarks: `hpc/schedulers/slurm/benchmark.sbatch`.

Notes:

- Adjust `--gres`, `--mem`, `--time`, partitions to your facility
  (`sinfo`); nothing cluster-specific is baked in beyond placeholders.
- Long sequences are windowed inside adapters; batch budgets live in
  `hpc/configs/*.yaml`, not in the submit script.
- Failed tasks keep their partial shard artifacts + manifests; re-running
  reuses valid `.npy` files only.

## Local / non-scheduler

```bash
SEQ_FILE=sequences.jsonl MODEL=fixture-test hpc/schedulers/local/run_embeddings.sh
# WORKERS=4 for multi-process sharding on one node
```

## Apptainer (where Docker is unavailable)

Build `hpc/containers/apptainer/EnzymeX.def` on a system with Apptainer,
then run the `.sif` with the same CLI. Pin base-image digests at build time;
the definition intentionally leaves facility specifics open.

## Snakemake

`hpc/workflows/Snakefile` stages shards with the site executor of choice
(e.g. `--executor slurm`); it is a thin wrapper around the tested worker,
not a second implementation.

## Other schedulers (PBS/SGE/LSF)

`schedulers` discovery already probes `qsub`/`bsub`. Porting the Slurm
template is mechanical: one task = one shard dir + worker invocation.
