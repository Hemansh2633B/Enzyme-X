# Multi-Node Execution — design and verification status

**Status: designed, not yet verified on a multi-node system.** This page
records the intended architecture so the first cluster deployment is a
configuration exercise, not a redesign.

## Intended topology

```text
Login/coordinator node          Compute nodes (Slurm)
───────────────────             ─────────────────────
WorkflowRunner ──► SlurmScheduler ──► sbatch per stage/array element
       │                                     │
       │ job store (shared FS)               ▼
       └────────────── artifact store (shared FS: manifests + outputs)
                             │
                             ▼
                   Coordinator validation → DB ingestion
```

- The coordinator submits independent stages; Slurm arrays fan out
  embedding shards and hyperparameter trials across nodes.
- Workers write only to the shared artifact store (per-task directories
  with atomic renames) — never to the coordinator's database.
- The coordinator validates checksums on completion and ingests
  centrally. Node-local `/tmp` is used only for staging; nothing
  durable lives there.

## What exists today

- `SlurmScheduler` with submission/status/cancel/arrays (unit-tested
  with a fake scheduler binary).
- `.sbatch` templates for the standard workloads with placeholders for
  facility partition/account (SLURM_EXECUTION.md).
- Discovery of Slurm presence/version and in-allocation environment.
- Planner reporting `slurm_multi_node_capable` when sbatch + affinity
  are visible.

## What remains unverified

Everything that needs a real cluster: shared-filesystem semantics under
concurrent atomic renames, array scheduling behaviour, wall-time
accounting, GPU GRES naming variance between clusters, and data-transfer
costs. Until a run completes on a supported multi-node environment, any
multi-node claim — including scaling numbers — must be labelled
**unverified**. The benchmark suite reports the multi-node arm as
`unavailable` rather than estimating it.
