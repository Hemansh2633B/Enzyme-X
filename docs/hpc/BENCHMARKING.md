# Benchmarking

Suite: `hpc/benchmarks/` (`throughput.py`, `scaling.py`, `memory.py`,
`gpu_monitor.py`). Rules:

- Report **real measurements only** — machine, model, seed, repeats and
  variance included; warm-up runs excluded from timing; no ideal-scaling
  claims.
- Fixture-model runs measure *plumbing* and are labelled
  `evidence_class: synthetic-benchmark` in every output.
- GPU numbers require GPU hardware; `gpu_monitor.py` prints
  `{"available": false, ...}` rather than inventing utilisation.

## Protocols

**Throughput** — seeded synthetic sequences (50–400 aa), 1 warm-up + 3 timed
repeats, report seq/s and residues/s per repeat.

**Scaling** — identical input at 1/2/4 workers; report wall time, speedup
vs 1 worker, and efficiency (speedup ÷ workers).

**Memory** — `ru_maxrss` before/after (Linux KiB) for the fixture worker;
for real models also record `nvidia-smi` peak via `gpu_monitor.py` sampled
during the run.

**Training** — compare sequential vs parallel execution of independent
model families/folds on the same dataset version and split; report
wall time and per-trial provenance (Phase 5 search history).

## Running

```bash
PYTHONPATH=src python3 hpc/benchmarks/throughput.py --n 500 --model fixture-test
PYTHONPATH=src python3 hpc/benchmarks/scaling.py --n 240
python3 hpc/benchmarks/gpu_monitor.py
```
