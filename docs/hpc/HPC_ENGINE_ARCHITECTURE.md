# HPC Engine Architecture (Sprint 4)

Enzyme-X's HPC subsystem turns research workloads into deterministic,
resumable, artifact-producing tasks executed through one scheduler
interface — locally, on a GPU host, or on an academic Slurm cluster,
with only configuration changing between the three.

## Layers

```text
CLI / API / dashboard
        │
        ▼
Workflow DAG (hpc/workflow.py) ──► Scheduler interface (hpc/scheduler.py)
        │                                ├── LocalScheduler (TaskExecutor)
        │                                └── SlurmScheduler (sbatch/squeue/scancel)
        ▼
TaskExecutor (hpc/executor.py)     Resource planner (hpc/resource_planner.py)
checkpoint · retry · resume        hardware discovery (hpc/hardware.py)
        │                                │
        ▼                                ▼
Immutable artifacts + manifests (hpc/tasks.py)   Job store (hpc/jobs.py)
        │
        ▼
Central coordination: validation → ingestion into the relational DB
(the database remains the authoritative scientific record; workers
never write to it concurrently)
```

Plus: length-bucketed batch planning (`hpc/planning.py`), the
artifact-based embedding worker (`hpc/worker.py`), controlled CPU
parallelism (`hpc/parallel.py`), telemetry (`hpc/monitoring.py`), and
measured benchmarks (`hpc/benchmarks.py`).

## Key invariants

- **Task identity is content-derived** (type + config + input checksums
  + seed). Worker assignment and resources never enter identity, so
  caching/resume is safe across hosts.
- **Workers produce artifacts, coordinators ingest.** No independent
  HPC worker writes to shared SQLite.
- **Failures are first-class**: permanent failures fail fast, transient
  failures retry with recorded attempts, downstream workflow stages
  block rather than skip.
- **No fabricated hardware**: GPU/Slurm work refuses honestly when the
  hardware/scheduler is not actually visible.
- **Estimates are labelled**: planner outputs distinguish heuristic
  estimates from measurements derived from historical runs.

## What is verified where (2026-12-27)

| Capability | Status |
|---|---|
| Hardware discovery (CPU/RAM/GPU/Slurm/containers) | Implemented + unit-tested (this sandbox: 2 logical CPUs, no GPU) |
| Local execution, checkpoint/resume, retry | Implemented + unit-tested |
| Workflow DAG (local, resumable) | Implemented + unit-tested |
| Slurm command generation + lifecycle | Implemented + unit-tested with fake sbatch/squeue/scancel |
| Slurm on a real cluster | Unverified (no cluster available) |
| Multi-GPU assignment logic | Implemented + unit-tested (fake hardware dicts) |
| GPU benchmark arms | Unavailable here — reported as such, never fabricated |
| Multi-node execution | Unverified (documented design only) |

See RESOURCE_DISCOVERY.md, LOCAL_EXECUTION.md, SLURM_EXECUTION.md,
WORKFLOW_ORCHESTRATION.md, CHECKPOINTING_AND_RECOVERY.md,
ARTIFACT_ARCHITECTURE.md, MULTI_GPU_EXECUTION.md, MULTI_NODE_EXECUTION.md,
APPTAINER_GUIDE.md, PERFORMANCE_BENCHMARKS.md.
