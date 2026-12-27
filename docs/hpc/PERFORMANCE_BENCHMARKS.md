# Performance Benchmarks (measured, sandbox-honest)

Run: `enzyme-x hpc benchmark [--quick]` → `<data_dir>/hpc/reports/benchmark_suite.json`
(API: `GET /api/v1/hpc/benchmarks` reads the persisted report; benchmarks
never execute inside HTTP handlers).

Definitions: speedup `S(p) = T(1)/T(p)`, parallel efficiency `E(p) = S(p)/p`.
Every figure is measured on the host that ran it, with its discovery
snapshot (CPU model, affinity, RAM, GPUs) recorded in the report.
Synthetic fixture workloads measure orchestration plumbing — they are
labelled `synthetic_benchmark_plumbing` in the report and are not
biological throughput. Sprint 8 GPU status/harness:
[REAL_GPU_BENCHMARKS.md](REAL_GPU_BENCHMARKS.md) (single-device engine;
throughput unverified until the harness runs on GPU hardware).

## Measured 2026-12-27 (development sandbox)

Host: Intel Xeon @ 2.60 GHz, 2 logical CPUs (affinity 2), ~4 GiB RAM, no GPU.

### CPU scaling — synthetic numeric chunks (24 chunks, warm-up excluded)

| Workers (requested → effective) | Runtime (s) | Speedup S(p) | Efficiency E(p) | Throughput (chunks/s) |
|---|---|---|---|---|
| 1 → 1 | 0.058 | 1.00 | 1.00 | ≈414 |
| 2 → 2 | 0.042 | 1.38 | 0.69 | ≈571 |
| 4 → 2 (capped by affinity) | 0.042 | 1.39 | 0.35 (vs requested) | ≈571 |

Reading: the second core helps (69% efficiency on tiny chunks where
spawn/scheduling overhead is proportionally large); requesting 4 workers
on 2 affinities is correctly capped by the thread budget rather than
oversubscribing.

### Embedding throughput — fixture-model shard (plumbing only)

24 fixture items (120–146 residues): ≈349 items/s, ≈50,700 residues/s,
0.069 s wall. The fixture model emits test-fill vectors; this measures
sharding/batching/artifact-writing overhead, not model inference.

### Unavailable arms (reported, not estimated)

- GPU inference: `unavailable` — no GPU visible in discovery.
- Multi-node: `unavailable` — no Slurm/multi-node environment detected.

## Benchmark workloads covered by the suite

1. Embedding generation (fixture plumbing; real-model arm on GPU hosts)
2. CPU scaling / task throughput (above)
3. GPU status arm (honest unavailable here)
4. Multi-node arm (honest unavailable here)

Planned arms once hardware exists: MMseqs2 clustering throughput,
Foldseek processing, structure-prediction scheduling throughput,
regression-training scaling, hyperparameter-trial throughput,
end-to-end workflow wall time. Each must record host discovery +
repetitions + variability; first-use spawn overhead is warmed up and
excluded from steady-state timings.


## Measured 2026-12-27 (Kaggle 2× Tesla T4)

Host discovery (`enzyme-x hpc hardware --json`, Stage 6 summary):
2× NVIDIA Tesla T4 (15,360 MiB each, compute capability 7.5, driver
580.178.04), CUDA 13.0 (`nvcc` 13.0.88), Intel Xeon @ 2.00 GHz,
4 logical cores, 33,658,019,840 B RAM (cgroup limit 32,212,254,720 B),
disk 20,957,446,144 B total / 16,967,467,008 B free, Python 3.13.16,
torch 2.11.0+cu130. `recommended_profile: multi_gpu`. No Slurm,
containers, workflow engines, or bioinformatics tools detected
(all `null`, reported not assumed).

### Quick benchmark suite (`hpc benchmark --quick`)

| Arm | Status on Kaggle |
|---|---|
| cpu_scaling | `synthetic_cpu_numeric_chunks` (plumbing) |
| embedding_throughput | `fixture_embedding_shard` (plumbing) |
| gpu | `hardware_visible_not_benchmarked` |
| multi_node | `unavailable` |

Report: `<data_dir>/hpc/reports/benchmark_suite.json` (2.6 KiB).
The quick suite does **not** measure a GPU arm even with 2×T4 visible —
recorded as-is; no throughput figure is claimed from it.

### Real GPU workload measured this session

ESM2 embedding generation (Stage 3): `facebook/esm2_t33_650M_UR50D`,
fp16 on CUDA, **317 proteins embedded, 0 failed**, single execution
`9807f78b-4a75-4692-9d23-8e0c10522d14`. This is the first measured
real-model GPU inference in this project (sandbox had no GPU). A
per-protein throughput figure is not quoted: weights were cached and
the run completed within the same minute as model load, so a precise
steady-state rate was not isolated.
