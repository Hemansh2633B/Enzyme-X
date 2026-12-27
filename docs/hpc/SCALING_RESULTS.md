# Scaling Results

## Sprint 4 measured suite (2026-12-27)

`enzyme-x hpc benchmark` (see PERFORMANCE_BENCHMARKS.md for protocol and
definitions S(p)=T(1)/T(p), E(p)=S(p)/p):

| Arm | Result |
|---|---|
| CPU scaling (synthetic chunks) | 1 worker 0.058 s → 2 workers 0.042 s (**S=1.38×, E=0.69**); 4 requested correctly capped to affinity 2 |
| Fixture embedding shard | ≈349 items/s, ≈50,700 residues/s (plumbing overhead only) |
| GPU | unavailable (no GPU in sandbox) — reported, not estimated |
| Multi-node | unavailable (no Slurm environment) — reported, not estimated |

Phase 7 measurements below remain the historical record.


## Measured (this sandbox, 2026-12-27)

Environment: 2 logical CPUs, ~4 GiB RAM, no GPU, no Slurm. Model:
`fixture-test` (procedural test double — **plumbing only, SYNTHETIC**).
Sequences: seeded synthetic, 50–400 aa.

### Throughput (single worker, n=60, 3 repeats after warm-up)

| Repeat | Elapsed (s) | Sequences/s |
|---|---|---|
| 1 | 0.225 | 268.1 |
| 2 | 0.226 | 266.7 |
| 3 | 0.225 | 267.0 |

Repeat variance < 1% — the pipeline is I/O+hashing bound at this size,
as expected for the fixture model. These numbers say nothing about any
real protein language model.

### Worker scaling (n=180)

| Workers | Elapsed (s) | Seq/s | Speedup vs 1 | Efficiency |
|---|---|---|---|---|
| 1 | 0.743 | 242.8 | 1.00× | 1.00 |
| 2 | 0.380 | 475.6 | 1.95× | 0.98 |
| 4 | 0.412 | 439.2 | 1.81× | 0.45 |

Interpretation: with only 2 CPUs, 4 worker processes oversubscribe and
efficiency collapses — exactly the behaviour the planner (LPT sharding,
bounded workers) is designed to expose rather than hide. On GPU hardware
the embedding kernel is compute-bound and sharding efficiency should be
higher, but **no GPU scaling is claimed**: it must be measured with
`hpc/benchmarks/scaling.py --model <real-model>` on the target cluster.

### End-to-end (synthetic demo)

`scripts/end_to_end_example.py` (n=60, 2 workers): 60 created / 0 failed,
plus audit/train/Pareto/manifest stages; completes in ~2.5 s in-sandbox.

## Not measured (unavailable here)

- Any real checkpoint (ESM-2/ESMC/ProtT5) throughput — no torch/GPU/weights.
- Multi-GPU/multi-node scaling — no GPU/scheduler.
- Training throughput at scale — no real dataset (Phase 2 blocker).

These are listed as blockers in `IMPLEMENTATION_STATUS.md`, not estimated.
