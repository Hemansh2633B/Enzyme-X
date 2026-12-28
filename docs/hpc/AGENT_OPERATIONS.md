# Agent HPC operations (Milestone 8)

Agents can inspect this deployment's compute, estimate and plan registered workloads,
submit approved jobs to the **existing** scheduler, track them, cancel or resume where the
workload really supports it, and retrieve checksum-verified artifacts with a
reproducibility manifest.

There is no second scheduler and no second job database. Submission goes through
`enzyme_x.hpc.scheduler` (`LocalScheduler` / `SlurmScheduler`), execution through
`enzyme_x.hpc.executor.TaskExecutor`, and every record is a `JobRecord` in the store the
earlier milestones already write (`<data_dir>/hpc/jobs`). What this layer adds is the
contract an autonomous agent needs: a closed catalogue, fixed command builders, budgets,
approvals, isolation and verification.

## Tools

| Tool | Tier | What it does | Touches a queue? |
|---|---|---|---|
| `hpc.inspect_hardware` | read | CPU, memory, GPU, scheduler inventory | no |
| `hpc.inspect_readiness` | read | which registered workloads can run here, and why not | no |
| `hpc.inspect_available_tools` | read | per-workload software availability (required vs optional) | no |
| `hpc.estimate_resources` | read | CPU/RAM/GPU/VRAM/time estimate, labelled `heuristic_estimate` or `measured_history` | no |
| `hpc.estimate_storage` | read | expected artifact bytes | no |
| `hpc.plan_workflow` | read | ordered stages with per-stage estimates and budget deltas | no |
| `hpc.jobs` | read | recent job records | no |
| `hpc.job_status` | read | one record, refreshed from its owning scheduler where possible | no |
| `hpc.stream_or_retrieve_logs` | read | tail stdout/stderr, or continue from a byte offset | no |
| `hpc.list_artifacts` | read | manifest artifacts with checksum and verification state | no |
| `hpc.retrieve_artifact` | read | locate one artifact, verified against its recorded checksum | no |
| `hpc.verify_artifact_checksum` | read | re-hash and compare with the manifest and any expected sha256 | no |
| `hpc.submit_job` | compute | validate → verify inputs → estimate → approve → budget → submit | **yes** |
| `hpc.cancel_job` | compute | cancel a queued or running job | **yes** |
| `hpc.resume_job` | compute | resume a failed/cancelled checkpointing job | **yes** |
| `hpc.export_reproducibility_manifest` | compute | archival run record (inputs by checksum, parameters, resources, versions) | no |

Read tools are safe to call in a loop. `hpc.submit_job` is the only way to spend compute.

## Registered workloads

An agent chooses a workload key and values for its **declared parameters**. It cannot
supply a command, an extra flag, an environment variable or a work directory — those come
from the definition.

| Workload key | Kind | GPU | Checkpoint | Notes |
|---|---|---|---|---|
| `embedding_generation` | embeddings | optional | **yes** | shard worker reuses per-sequence `.npy` artifacts with matching checksums |
| `sequence_search_mmseqs` | sequence search | no | no | protein-operations MMseqs2 path and its configured thresholds |
| `sequence_clustering` | sequence search | no | no | same MMseqs2 path |
| `structure_prediction` | structure prediction | **required** | no | one engine per run; output is a prediction, never an experimental structure |
| `interaction_prediction` | interaction modelling | **required** | no | hypothesis only; confidence fields travel with it |
| `structural_features` | feature extraction | no | no | DSSP/FreeSASA optional; the result reports what actually ran |
| `regression_training` | regression | no | no | locked-test and eligibility rules live in the ML layer |
| `hyperparameter_optimisation` | hyperparameter optimisation | no | no | trial table + best-parameter record |
| `feature_ablation` | batch analysis | no | no | needs a versioned dataset id |
| `active_learning_benchmark` | batch analysis | no | no | retrospective benchmark, not prospective selection |

Command builders emit **argv lists**, never shell strings. String parameters are rejected
when they start with `-`, contain a newline/NUL, exceed 200 characters, or fail the token
pattern — a value cannot become a flag.

## Execution rules

* **Isolated work directories.** `<data_dir>/hpc/tasks/<task_id>/` holds `inputs/`,
  `outputs/`, `logs/` and `tmp/`. Inputs are copied in and re-hashed; the command runs with
  `cwd=outputs/`, so relative outputs stay in the job's directory.
* **Environment allowlist.** A job receives the intersection of a base allowlist, the
  workload's declared keys and an operator allowlist (`ENZYME_X_HPC_ENV_ALLOWLIST`), plus
  `ENZYME_X_HPC_*` pointers to its own mounts. Anything whose name looks like a secret is
  withheld and the record names the withheld keys.
* **Evidence captured.** stdout/stderr per attempt, exit code, scheduler job id, resource
  request, resource usage when the scheduler reports it, software versions where known, and
  timestamps — all in the job record and its manifest.
* **Retries.** Only the executor's bounded retry policy, and only for transient failures.
  Re-running different settings is a *different* task identity, so it appears as a new job
  record instead of overwriting the first one.
* **Resume.** Only for checkpointing workloads (`supports_checkpoint=true`), only for
  `failed`/`cancelled` jobs, and always as a new record linked by `resumed_from`. The
  embedding worker reuses completed per-sequence artifacts; everything it cannot check
  point is recomputed and the outcome says so.
* **Honest telemetry.** No GPU visible ⇒ no GPU metrics. `resource_usage` may be
  `{"source": "sacct", "elapsed": ..., "max_rss": ...}`, `{"source": "squeue"}` (queued, no
  usage yet), `{"source": "local_executor", ...}`, or explicitly unavailable.

## Budgets and approvals

Submission is refused, before a record exists, when any of these is exceeded:

| Setting | Default | Meaning |
|---|---|---|
| `HPC_AGENT_MAX_JOBS_PER_WINDOW` | 20 | agent jobs inside the rolling window |
| `HPC_AGENT_WINDOW_HOURS` | 24 | window length |
| `HPC_AGENT_MAX_JOBS_PER_SESSION` | 10 | jobs for one research session |
| `HPC_AGENT_MAX_CONCURRENT` | 4 | queued + running jobs from this deployment |
| `HPC_AGENT_MAX_CPU_HOURS` | 96 | CPU-hours inside the window |
| `HPC_AGENT_MAX_GPU_HOURS` | 16 | GPU-hours inside the window |
| `HPC_AGENT_MAX_WALLTIME_MINUTES` | 720 | per-job wall clock |
| `HPC_AGENT_MAX_STORAGE_GB` | 200 | recorded + planned artifact bytes |

Consumption is derived from the job records already on disk (no separate ledger). A
session-bound submission also checks the research session's own budget through
`IterationManager`; the two sets of violations are reported together.

Approval is code, not prompt text:

* the harness gate (`HarnessPolicy.decide`) sees `hpc.submit_job` as
  `expensive_compute` (or `external_submission` for a real queue) and demands
  `egir_decision:hpc_submit:<workload>`;
* submission thresholds add: any GPU run, any queue submission, more than
  `HPC_AGENT_AUTO_APPROVE_CPU_HOURS` (0.5 h) of CPU work, ≥ 240 min wall clock, ≥ 50 GiB
  of expected artifacts.

An approved call records `{approver, reference, rationale, approved_at, step_key}` on the
job. "The agent said it was fine" is not an approval.

Multi-GPU requests are refused rather than serialised: one submitted task is one process on
at most one GPU. Item-level fan-out exists in the resource planner as *separate* per-GPU
tasks; splitting a model across GPUs (tensor/pipeline parallelism), DDP/FSDP training and
multi-node execution are not implemented.

## Artifacts and reproducibility

```bash
enzyme-x mcp call hpc.list_artifacts     --args '{"job_id":"local-…"}'
enzyme-x mcp call hpc.retrieve_artifact  --args '{"job_id":"local-…","name":"result.json"}'
enzyme-x mcp call hpc.verify_artifact_checksum \
  --args '{"job_id":"local-…","name":"result.json"}'
enzyme-x mcp call hpc.export_reproducibility_manifest --args '{"job_id":"local-…"}'
```

`hpc.verify_artifact_checksum` re-hashes the file and compares it with the manifest and any
expected checksum; a mismatch is a typed refusal (`artifact_checksum_mismatch`), because a
corrupted output must be re-run, not reused.

The reproducibility manifest (`enzyme_x.hpc.reproducibility/1`) records the job, the
workload definition version, parameters with paths rewritten as `<input:name>` /
`<output:name>`, the command template, input checksums, the resource request, the *measured*
usage if any, software versions, approval, artifacts with checksums, which environment keys
were allowed (names only) and which numbers were estimates. It is written to
`<data_dir>/hpc/operations/hpc/` through the shared artifact store and returned with its
checksum.

## Schedulers and remote compute

* `local` (in-process, `LocalScheduler`): the default when `sbatch`/`squeue` are absent.
  It cannot survive the process, and the tools say so.
* `slurm` (`SlurmScheduler`): `sbatch --parsable`, `squeue`, `sacct` for final state and
  measured elapsed/MaxRSS, `scancel`. Partition and account come from
  `HPC_SLURM_PARTITION` / `HPC_SLURM_ACCOUNT`.
* `remote`: an **operator-configured** executor. Enzyme-X ships no Kaggle/Colab credentials
  and never reads them from the environment. An operator sets

  ```bash
  HPC_REMOTE_EXECUTOR=my_package.remote:build_executor
  ```

  where `build_executor(settings)` returns an object with `describe()` and
  `scheduler(store_dir)`. A ready-made `CommandLineRemoteExecutor(target, command_runner)`
  wraps any runner that executes argv on the remote host (for example over `ssh`); the
  runner — and therefore every credential — belongs to the operator. Descriptions that
  contain secret-looking keys, or hosts containing `@`/`://`, are refused. With nothing
  configured, `hpc_remote_executor` raises `remote_not_configured` with the exact setting to
  add.

## CLI

A supervisor can drive the same operations without an MCP client:

```bash
enzyme-x hpc agent workloads                 # catalogue: keys, parameters, bounds, software
enzyme-x hpc agent readiness                 # what this host can run, and why not
enzyme-x hpc agent estimate embedding_generation --items 200 --sequence-length 300
enzyme-x hpc agent plan embedding_generation regression_training --items 200
enzyme-x hpc agent submit embedding_generation \
  --params '{"input":"records.jsonl"}' --input records.jsonl=/data/records.jsonl \
  --items 200 --approver "Dr. Reviewer" --reference lab-notebook-17
enzyme-x hpc agent status local-…
enzyme-x hpc agent cancel slurm-…
enzyme-x hpc agent resume local-… --approver "Dr. Reviewer"
enzyme-x hpc agent manifest local-…
```

## MCP equivalents

```bash
enzyme-x mcp call hpc.inspect_readiness
enzyme-x mcp call hpc.estimate_resources \
  --args '{"workload":"embedding_generation","items":200,"sequence_length":300}'
enzyme-x mcp call hpc.plan_workflow \
  --args '{"workloads":["embedding_generation","regression_training"],"items":200}'
enzyme-x mcp call hpc.submit_job \
  --args '{"workload":"embedding_generation","parameters":{"input":"records.jsonl"},
           "items":200,"inputs":{"records.jsonl":"/data/records.jsonl"},
           "approval_approver":"Dr. Reviewer","approval_reference":"lab-notebook-17"}'
enzyme-x mcp call hpc.job_status --args '{"job_id":"local-…"}'
enzyme-x mcp call hpc.stream_or_retrieve_logs --args '{"job_id":"local-…","tail_lines":80}'
enzyme-x mcp call hpc.cancel_job --args '{"job_id":"slurm-…"}'
enzyme-x mcp call hpc.resume_job --args '{"job_id":"local-…","approval_approver":"Dr. Reviewer"}'
```

`hpc.submit_job` requires the compute tier: `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS=true` (or
write tools).

## Tests

`tests/unit/test_hpc_operations.py` covers the whole path with no cluster: a fake
`sbatch/squeue/sacct/scancel` runner, a fake GPU inventory, approval refusals, budget
denials, cancelled jobs, timeouts, failed jobs, input and artifact checksum mismatches,
checkpoint recovery and the remote-executor interface. Local submissions execute a tiny
real subprocess, so the executor, manifests and logs are exercised rather than mocked.

## What this deliberately does not do

* no distributed or multi-GPU model execution, and no claim of either;
* no fabricated GPU metrics or runtimes on hosts that cannot provide them;
* no arbitrary commands, no shell, no agent-supplied environment;
* no credentials for third-party compute, and no silent fallback to a cloud service;
* no promotion of a partial or unverified artifact to evidence.
