# Real GPU Benchmarks (Sprint 8 status: harness ready, measurement unverified)

## 1. What the historical Kaggle run actually used

Code inspection (Sprint 8, `src/enzyme_x/protein_intelligence/`):

- `EmbeddingModelConfig.device` accepts `auto | cpu | cuda | cuda:N` —
  a **single** device string; the ESM2 adapter resolves to that one
  device (`esm2.py`: `"cuda" if torch.cuda.is_available() else "cpu"`).
- `ProteinIntelligenceService.generate_embeddings_batch` builds **one**
  adapter and runs length-bucketed batches sequentially through it.
  No `DataParallel`, no DDP, no cross-device sharding anywhere in the
  embeddings package (grepped).
- Therefore the recorded Stage 3 run (`embeddings generate --all
  --device cuda`, execution `9807f78b…`, 317 proteins, 0 failed) used
  **one Tesla T4** (the default CUDA device). The second T4 was idle
  for inference. Any multi-GPU claim from that run would be false.

Throughput from that run is **not quotable**: weights were already
cached, model load and 317 small-protein batches completed inside one
minute-scale window, and neither wall-clock decomposition nor peak
memory/utilisation was recorded. `hpc benchmark --quick` on the same
host honestly reported `gpu: hardware_visible_not_benchmarked`
(fixture/synthetic arms only). See
[PERFORMANCE_BENCHMARKS.md](PERFORMANCE_BENCHMARKS.md) for the
discovery snapshot and quick-suite table.

## 2. Harness (delivered Sprint 8, unverified until run on GPU hardware)

`scripts/gpu_embedding_benchmark.py` measures the existing engine:

- **Cold pass** (`force=True`): every identifier recomputed —
  wall time, peak `torch.cuda.max_memory_allocated`, created count.
- **Cached pass** (no force): wall time + reused count — proves the
  content-addressed cache path (expected: ~all reused, seconds).
- Device properties (name, total MiB, CC, device count), torch/CUDA
  versions, full model config, batch plan; optional `nvidia-smi`
  utilisation/memory sampler during runs.
- Without torch/CUDA it writes `{"status": "unavailable", ...}` —
  Sprint 8 executed it in this sandbox: unavailable (correctly).

## 3. Protocol for a defensible measurement

```bash
# Same inputs, same model revision pinnned, fp16, per device:
PYTHONPATH=src python3 scripts/gpu_embedding_benchmark.py --all --device cuda:0 --out gpu0.json
PYTHONPATH=src python3 scripts/gpu_embedding_benchmark.py --all --device cuda:1 --out gpu1.json
```

Report, per device: cold wall time, steady-state throughput
(seq/s and residues/s on identical inputs), peak allocated MiB,
sampled utilisation (mean/max), CPU RAM, batch-plan buckets, cache
created/reused counts, failures. Cold-start (weights load) reported
separately from steady state. A **two-GPU scaling number requires a
parallel launcher** (two processes, disjoint identifier shards,
shared cache discipline) — sequential cuda:0 + cuda:1 runs must never
be summed into a speedup. Until such a launcher exists and is
measured, multi-GPU embedding throughput remains **unimplemented +
unverified**, and single-GPU throughput (when measured) is the only
quotable GPU figure.

## 4. Status

| Claim | Status |
|---|---|
| 2× T4 visible, `multi_gpu` profile recommended | Measured (discovery) |
| ESM2-650M inference ran on GPU (317 seqs, 0 failed) | Measured (historical execution, 1 device) |
| GPU throughput (seq/s, peak memory, utilisation) | **Unverified** — harness ready (§2–3) |
| Multi-GPU scaling | **Not implemented** in embedding engine; unverified |
| Multi-node execution | Unverified (no Slurm environment ever available) |

No GPU hours should be burned merely to demonstrate utilisation;
run §3 once, on a pinned revision, when the next real embedding
campaign is scheduled anyway.
