# Multi-GPU Guide

## Model: shard workers, not data parallelism

Embedding generation is embarrassingly parallel across sequences. Enzyme-X
therefore shards *work* (whole length-bucketed batches) across processes
instead of using DDP:

- One worker process per GPU (`--workers N`), each constructing its own
  adapter instance (`enzyme_x.hpc.worker._worker_process`).
- Batches are pre-planned under a residue budget and LPT-balanced, so tail
  effects are bounded and every artifact is independently resumable.
- CPU training trials launched alongside must use `n_jobs: 1` per trial
  (see `hpc/configs/multi_gpu.yaml`) to avoid nested oversubscription.

On Slurm, prefer one *task* per GPU (array jobs, `MULTI_GPU` = array size)
over one task with N processes: per-task GPU isolation, accounting and
restart granularity are all better. Set `CUDA_VISIBLE_DEVICES` per task if
your facility requires it.

## Configuration

```bash
# Single node, 4 GPUs:
PYTHONPATH=src python3 -m enzyme_x.hpc.worker \
  --input sequences.jsonl --model esm2-650m \
  --out derived/shards/run-001 --workers 4 \
  --max-residues-per-batch 16384 --max-batch-size 32
```

Batch budgets are *starting points*: increase `--max-residues-per-batch`
until GPU memory headroom (via `hpc/benchmarks/gpu_monitor.py`) is
measured, not assumed. The ESM-2 adapter already falls back per-sequence
on OOM; other adapters fail the item loudly (recorded in the manifest)
rather than silently truncating.

## Verification

After a run: `combined-summary.json` reports per-shard created/reused/
failed; spot-check artifact checksums against `manifest.jsonl`. Scaling
expectations must come from measurements on the target hardware —
see `SCALING_RESULTS.md` for the CPU-sandbox plumbing numbers and why
GPU efficiency is expected to be higher (compute-bound) but **unmeasured**
here.
