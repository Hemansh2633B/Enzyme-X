# Sprint 4+5 Final Report — HPC Engine + Advanced Scientific ML

Date: 2026-12-27 · Branch: `arena/0f21706d-enzyme-x` · Base: Sprint 2+3
(PR #18). All work extends existing subsystems; no existing public
behaviour was removed.

## Phase 4A — HPC foundation ✅ implemented + tested

- Hardware discovery v2 (`hpc/hardware.py`): CPU model/affinity/load,
  memory + cgroup limits, GPU free memory/utilisation/compute
  capability + CUDA runtime version (labelled by source), Slurm version
  + in-allocation environment, recommended profile, explicit
  `unsupported_requirements`. Verified on this sandbox (Xeon, 2 logical
  CPUs, no GPU): reported as `cpu_local` with GPU absence stated.
- Task identity + artifact manifests (`hpc/tasks.py`): content-derived
  ids, SHA-256 input/output checksums, sealed manifests, validation
  that detects tampering.
- Executor (`hpc/executor.py`): checkpointing, transient-retry vs
  permanent fail-fast, resume-by-validation, command/callable tasks.
- Job store (`hpc/jobs.py`): atomic JSON records; execution report
  aggregates statuses/durations/attempts.
- Scheduler abstraction (`hpc/scheduler.py`): `LocalScheduler`
  (sync/async, cancel) and `SlurmScheduler` (sbatch generation with
  operator partition/account, array submission, status via
  squeue/sacct, cancel) — Slurm path unit-tested with a fake scheduler
  binary; **real-cluster execution unverified**.
- Resource planner (`hpc/resource_planner.py`): workload-aware plans
  with labelled estimated-vs-measured runtimes, GPU assignment, batch
  plans and explicit limitations; no hardcoded hardware.

## Phase 4B — Workflow orchestration ✅ implemented + tested

- DAG runner (`hpc/workflow.py`): topological execution, cycle
  rejection, failure-blocks-downstream, per-stage caching, sealed
  workflow manifests. Demo workflow completes locally and reuses all
  stages on rerun.
- Snakemake evaluated and deliberately **not** adopted as the in-package
  engine (documented in WORKFLOW_ORCHESTRATION.md); the facility
  Snakefile remains an optional outer shell over the same worker entry
  points.
- Standard research workflow (`dataset_build → embedding → structure →
  features → training → evaluation → report`) declared as command
  stages wrapping tested CLI entry points.

## Phase 4C — Fault tolerance ✅ implemented + tested

Transient/permanent classification, recorded attempts, checksum-gated
reuse, partial-output recovery, corrupt-output recomputation — all
demonstrated in `tests/unit/test_sprint45_hpc.py`. Training
reproducibility contract is the sealed run manifest (deterministic
refit + guarded replay), documented in CHECKPOINTING_AND_RECOVERY.md.

## Phase 4D — Parallel execution ✅ implemented + tested (CPU); GPU logic tested, execution unverified

Controlled thread budgets (`hpc/parallel.py`) cap workers by affinity
and suspend-threadpool oversubscription; GPU assignment/sharding logic
unit-tested with fake hardware; multi-GPU training parallelism
deliberately not introduced (no validated neural workload). No GPU was
present in the sandbox, so no GPU throughput is claimed.

## Phase 4E — HPC benchmarks ✅ suite implemented; measured locally where possible

`hpc benchmark` suite (`hpc/benchmarks.py`) with honest unavailable
arms. Measured on this 2-CPU Xeon sandbox (2026-12-27):

| Arm | Result |
|---|---|
| CPU scaling (synthetic chunks, warm-up excluded) | 1 worker 0.058 s → 2 workers 0.042 s, **speedup 1.38×, efficiency 0.69**; 4 requested capped to affinity 2 |
| Fixture embedding shard | ≈349 items/s (≈50,700 residues/s) — plumbing overhead only |
| GPU | `unavailable` (none detected) |
| Multi-node | `unavailable` (no Slurm environment) |

Details: PERFORMANCE_BENCHMARKS.md, SCALING_RESULTS.md.

## Phase 5A — Model catalogue ✅ implemented + tested (synthetic plumbing)

Added kernel ridge, Huber, Matern-2.5 GP, stacking ensemble,
OOF-NNLS blending ensemble, and the multi-task heads container
(per-endpoint units preserved; missing labels excluded, never imputed).
Catalogue now 20 specs; all smoke-fit verified. No scientific ranking
exists (corpus empty).

## Phase 5B — Multimodal fusion ✅ implemented + tested

13 registered `cfg_*` configurations with availability reporting that
refuses cross-checkpoint embedding mixing; fold-local preprocessing
unchanged and enforced by pipeline factories (MULTIMODAL_FEATURE_FUSION.md).

## Phase 5C — Optuna ✅ implemented + tested; declared optional dependency

Seeded TPE over group-aware CV on training rows only (locked test
excluded first), pruning between folds, study export, nested group
evaluation with `insufficient_data` honesty below 6 groups. `optuna`
declared as its own extra; dependency-free randomized search fallback
retained. Smoke-verified (Ridge α≈0.177).

## Phase 5D — Group-aware validation + leakage audit ✅ implemented + tested

- `chronological` expanding-window splits (+ latest-year holdout);
  unknown-year rows excluded and counted; requires ≥3 years.
- `evaluation/leakage.py`: sequence/publication/cluster/replicate
  straddle detection + target-column heuristic; preprocessing leakage
  documented as structurally prevented (fold-local factories + tests).

## Phase 5E — Uncertainty + applicability domain ✅ implemented + tested

- Legacy OOF conformal audited and relabelled approximate (validity
  note in stored outputs); group-disjoint split-conformal and
  cross-conformal leave-fold-out methods with per-group coverage reports.
- Applicability domain: shrinkage-Mahalanobis + kNN distance signals
  over training-only references; legacy statuses preserved; locked test
  never used in thresholds.

## Phase 5F — Experiment management ✅ implemented + tested

Sealed unified manifests (dataset/ model/ feature/ split/ seed/
hardware/ software/ metrics/ artifacts), equivalence-checked comparison
with protocol-bound champion promotion, checksum-guarded replay,
registry list/detail across CLI + API + dashboard.

## Phase 5G — Integration ✅ complete

- CLI: `hpc hardware|doctor|resources|jobs|benchmark|workflow`;
  `prediction optimize|compare|leakage-audit|uncertainty-audit|benchmark|ablation`;
  `experiments list|compare|show|replay`.
- API: `/api/v1/hpc/*` (hardware/plan/resources/jobs/benchmarks),
  `/api/v1/prediction/experiments|comparisons|optimization|uncertainty/*`.
- Dashboard: Models & HPC view shows HPC jobs + resource plan +
  prediction experiments from live records with honest empty states.
- Docs: 8 new `docs/hpc/` pages (+ updated status/scaling/planning),
  12-page `docs/ml/` set, README/CHANGELOG/cli/api references updated.

## Verification (this sandbox, 2026-12-27)

| Check | Result |
|---|---|
| Unit tests | **386 passed, 9 skipped** (torch/catboost/xgboost absent) |
| Integration tests | **54 passed, 1 skipped** |
| New Sprint 4+5 tests | 21 HPC + 15 ML |
| ruff check / format | clean |
| mypy (189 files) | clean |
| Ruff security select | clean |
| Frontend build | passed |
| Wheel/sdist build | passed (artifacts discarded) |

## Honesty summary (never combined)

- **Implemented + tested locally**: hardware discovery, task/executor,
  local scheduler + workflow DAG, planner, benchmarks (CPU arms),
  catalogue additions, fusion configs, Optuna path, chronological
  splits, leakage audit, conformal extensions, extended AD, experiment
  manifests/comparison/replay, CLI/API/dashboard integration.
- **Implemented + fake-tested, unverified on real infrastructure**:
  Slurm submission/status/arrays (fake binaries), GPU assignment logic
  (fake hardware), Apptainer definition (no container runtime here).
- **Measured** (this host only): CPU scaling S=1.38× (E=0.69) at 2
  workers on synthetic chunks; fixture embedding plumbing rates.
- **Unavailable in this environment**: GPU inference/training
  benchmarks, multi-node execution, any real-data ML result (corpus
  empty; Sprint 1 gates intact; synthetic plumbing only).
- **Not claimed**: scientific superiority of any model/representation,
  calibrated coverage on unseen proteins, multi-node scaling.
