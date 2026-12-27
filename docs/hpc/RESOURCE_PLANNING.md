# Resource Planning

> Sprint 4 note: the workload-level planner is now `enzyme_x.hpc.resource_planner.plan_workload` (`enzyme-x hpc resources --workload …`), which returns worker counts, GPU assignment, CPU/memory budgets, batch plans, labelled estimated-vs-measured runtimes and explicit limitations. The Phase 7 `resource_plan()` summary below is retained for compatibility.

Hardware is **discovered at runtime** (`enzyme_x.hpc.hardware.discover_hardware`):
CPU count, RAM, disk, GPUs (via `nvidia-smi` when present), scheduler and
container binaries, and scientific tools (mmseqs2/foldseek/dssp/...).
No H100/A100/cluster topology is assumed anywhere in code or configs.

## Workload → preferred resource (from `resource_plan()`)

| Workload | Preferred | Fallback |
|---|---|---|
| Sequence embeddings | GPU (1 worker/GPU) | CPU batched |
| Sequence clustering (MMseqs2) | parallel CPU | — (CPU tool) |
| Structure search (Foldseek) | parallel CPU | — |
| Structure prediction | GPU | retrieve existing structures first |
| Tree regression | parallel CPU | — |
| Neural regression | GPU when justified | CPU (small data) |
| Hyperparameter search | bounded CPU/GPU per trial | sequential |
| Structural descriptors | parallel CPU | — |
| Molecular dynamics | GPU + multicore CPU | not run (see STRUCTURAL_ANALYSIS) |

## Profiles (`hpc/configs/`)

- `cpu.yaml` — correctness-first fallback; any host.
- `single_gpu.yaml` — one worker owns `cuda:0`, BF16, 16k-residue batches.
- `multi_gpu.yaml` — `--workers N` shard processes; trials use `n_jobs: 1`.
- `multi_node.yaml` — Slurm array of single-GPU tasks; per-shard artifact
  dirs; central aggregation afterwards (no shared-DB writes).

## Sizing method (measure, don't guess)

1. Run `hpc/benchmarks/throughput.py` with the real model on the target
   hardware (fixture-model numbers in `SCALING_RESULTS.md` are plumbing-only).
2. Estimate `sequences ≈ throughput × walltime`, residues likewise; add
   ≥20% headroom for I/O and tail batches; checkpoint per shard so arrays
   are resumable.
3. Storage: pooled embeddings are small (≤ few KB/sequence in fp32);
   residue-level artifacts dominate — enable only when needed
   (`save_residue_embeddings`), and budget `dimension × length × 4 B`
   per sequence.
4. Minimum viable / recommended / maximum tiers follow from the same
   measured throughput × available allocation; the planner prints the
   discovered hardware so estimates are auditable per facility.
