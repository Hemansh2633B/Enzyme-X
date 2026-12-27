# Performance Benchmarks (measured, sandbox-honest)

Run: `enzyme-x hpc benchmark [--quick]` → `<data_dir>/hpc/reports/benchmark_suite.json`
(API: `GET /api/v1/hpc/benchmarks` reads the persisted report; benchmarks
never execute inside HTTP handlers).

Definitions: speedup `S(p) = T(1)/T(p)`, parallel efficiency `E(p) = S(p)/p`.
Every figure is measured on the host that ran it, with its discovery
snapshot (CPU model, affinity, RAM, GPUs) recorded in the report.
Synthetic fixture workloads measure orchestration plumbing — they are
labelled `synthetic_benchmark_plumbing` in the report and are not
biological throughput.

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
