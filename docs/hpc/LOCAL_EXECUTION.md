# Local Execution

The local path runs the full engine on one machine — laptop, workstation
or login node — with no scheduler required. It is the default everywhere
and the path exercised in CI.

## How it works

`LocalScheduler` records every submission in the job store
(`<data_dir>/hpc/jobs/*.json`), then `TaskExecutor` runs the task:

```text
<data_dir>/hpc/tasks/<task_id>/
    state.json     lifecycle (pending→running→completed/failed, attempts)
    outputs/       immutable artifacts
    manifest.json  sealed artifact manifest with SHA-256 checksums
    logs/          per-attempt stdout/stderr (command tasks)
```

Synchronous submission (`wait=True`, the CLI default) returns the final
record; `wait=False` queues on a single background worker. GPU-requesting
tasks are refused when no GPU is visible in discovery — the engine never
pretends to have executed on hardware that is not there.

## Retry and resume

- Transient failures (timeouts, OOM-class, OS errors, non-zero exits)
  retry up to the policy's `max_attempts`; permanent failures
  (bad configuration, validation errors, exit code 2) fail fast.
- Re-submitting a completed task **reuses** its validated outputs
  (checksums re-verified first); corrupt or partial outputs recompute.
- See CHECKPOINTING_AND_RECOVERY.md for the full contract.

## Commands

```bash
enzyme-x hpc hardware
enzyme-x hpc doctor
enzyme-x hpc resources --workload embedding --items 1000
enzyme-x hpc workflow run demo        # resumable 3-stage proof workflow
enzyme-x hpc workflow run research    # standard evidence→model chain (command stages)
enzyme-x hpc jobs list
enzyme-x hpc jobs inspect <job_id>
enzyme-x hpc benchmark [--quick]
```

API equivalents are read-only over the same records (`/hpc/jobs`,
`/hpc/resources`, `/hpc/benchmarks`); benchmarks and workflows are never
executed inside HTTP handlers.
