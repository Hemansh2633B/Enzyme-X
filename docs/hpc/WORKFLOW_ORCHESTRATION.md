# Workflow Orchestration

## Engine decision

Sprint 4 evaluated Snakemake (https://snakemake.readthedocs.io/) as the
workflow engine and chose Enzyme-X's internal DAG runner
(`hpc/workflow.py`) as the single orchestrator, for documented reasons:

1. Enzyme-X steps are **Python-API first** — they need database
   sessions, content-addressed caches and provenance rows, which a
   shell-rule engine would have to wrap awkwardly per step.
2. Task identity/checkpointing is **content-addressed** (config + input
   checksums), not file-timestamp based; the internal runner expresses
   that directly and uniformly across local and Slurm backends.
3. Snakemake stays out of core dependencies (install weight, conflicts
   with the deliberately-lean core), while the existing top-level
   `hpc/workflows/Snakefile` remains available for facilities that
   prefer shell-level orchestration of the same `enzyme_x.hpc.worker`
   entry points. One orchestrator in the package; facility Snakefile as
   an optional outer shell — not two competing engines.

## Model

A `WorkflowSpec` is a list of stages with explicit `depends_on`. The
runner topologically levels the DAG (cycles are rejected), executes each
stage as a `TaskSpec` through the configured scheduler, and writes one
sealed workflow manifest:

- **Caching/resume**: a stage whose task artifacts validate is reused
  (`reused=true`) without re-running.
- **Failure propagation**: a failed stage blocks its dependents
  (`status=blocked` with reason) — stages are never silently skipped.
- **Replayability**: manifests record the full spec, per-stage job ids,
  task ids and statuses; `enzyme-x hpc workflow status <id>` reads them.

```bash
enzyme-x hpc workflow run demo       # 3-stage local proof workflow
enzyme-x hpc workflow run research   # standard chain (below)
enzyme-x hpc workflow run path/to/spec.json
enzyme-x hpc workflow status <workflow_id>
```

## Standard research workflow

`build_research_workflow()` declares the evidence-to-model chain as
command stages wrapping existing, tested CLI entry points:

```text
dataset_build → embedding_generation → structure_prediction →
structural_features → training → evaluation → report
```

Each stage is thin by design: scheduling, identity, caching and failure
handling live in the engine; the science stays in the services. Stages
whose prerequisites are unavailable (e.g. no embeddings generated yet)
fail honestly and block downstream — the manifest says exactly where
and why.
