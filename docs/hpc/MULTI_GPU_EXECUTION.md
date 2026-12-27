# Multi-GPU Execution

## Model

Independent protein workloads are embarrassingly parallel across GPUs:

- **Embeddings**: sequence collections are sharded reproducibly
  (`plan_batches` length-bucketing + `shard_batches` LPT balancing);
  one controlled inference worker process per GPU; outputs are
  immutable per-shard artifacts with checksums; incomplete shards
  resume by checksum validation (`hpc/worker.py`).
- **Structure prediction**: independent targets are distributed one per
  GPU (`plan_gpu_assignment`); retrieval/cache is consulted first inside
  the service so unnecessary predictions are never generated.
- **Never co-schedule two large models on one GPU** merely because both
  are queued: the planner assigns at most `tasks_per_gpu` (default 1)
  large-model tasks per device and reports the assignment explicitly.

## Training parallelism (deliberate restraint)

- scikit-learn/tree models: independent CPU jobs per model/fold/trial —
  no distributed training framework needed or used.
- Neural models: **no DDP/FSDP** is implemented, because Enzyme-X has no
  validated neural training workload that would benefit (MLP heads run
  on frozen embeddings, CPU-feasible at current data scales). Gradient
  accumulation/mixed precision are recorded as future options in the ML
  architecture doc, gated on a real workload existing first.

## GPU inference optimisation

The reusable inference path (embedding engine + worker) already applies:
dynamic length-bucketed batching (minimal padding), residue budgets per
batch (bounded activation memory), cache-aware reuse, per-item failure
isolation. BF16/FP16 selection is a model-config decision recorded in
provenance; FlashAttention/`torch.compile` are **not** enabled by
default anywhere — they require per-model numerical validation on real
hardware first (see GPU_INFERENCE_GUIDE.md).

## Verification status

Assignment logic and sharding are unit-tested with fake hardware
dicts; the worker's multi-process shape is integration-tested with the
fixture model. **No GPU benchmark exists yet** — the sandbox has no GPU,
and `hpc benchmark` says so explicitly instead of extrapolating. First
GPU numbers must come from a provisioned host via MODEL_INSTALLATION.md
recipes, recorded with checkpoint revisions and hardware in provenance.
