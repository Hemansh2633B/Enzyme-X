# Resource Discovery

`enzyme-x hpc hardware [--json]` (API: `GET /api/v1/hpc/hardware`) probes
the execution environment at runtime. Nothing is hardcoded; anything not
found is reported as unavailable with its source.

## CPU

- model string (`/proc/cpuinfo` → `platform.processor()` fallback)
- logical cores (`os.cpu_count()`), affinity count (`sched_getaffinity`)
- physical cores from `lscpu --parsable` when present
  (`physical_cores_source` says whether it was measured or unavailable —
  never guessed)
- load average (1/5/15 min) when the OS exposes it

## Memory

- total RAM (`SC_PHYS_PAGES`), available RAM (`SC_AVPHYS_PAGES`)
- cgroup v2/v1 memory limit when readable (containers/HPC allocations)

## GPU (NVIDIA first, extensible)

Via `nvidia-smi --query-gpu=name,memory.total,driver_version,memory.free,
utilization.gpu,compute_cap`: device name, total/free memory, driver
version, instantaneous utilisation, compute capability. CUDA runtime
version from `nvcc --version` when present (labelled by source; torch is
not imported for discovery). No GPU model is ever assumed.

## HPC environment

- scheduler executables (`sbatch`, `srun`, `squeue`, `qsub`, `bsub`)
- `sbatch --version` when available
- Slurm job environment (`SLURM_JOB_ID`, partition, nodes, CPUs/GPUs
  allocation, submit dir) when running inside an allocation

## Output contract

The report includes a **recommended profile**
(`cpu_local` | `single_gpu` | `multi_gpu` | `slurm_multi_node_capable`)
derived from the findings above, plus `unsupported_requirements` listing
what the current host cannot do (e.g. "no GPU visible; GPU workloads will
use CPU fallback"). The dashboard's HPC panel and `hpc doctor` read the
same structure; the doctor additionally checks optional Python stacks
(scikit-learn, Optuna) with remediation hints.
