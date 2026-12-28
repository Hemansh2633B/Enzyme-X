# Scripts

Standalone entry points that are *not* part of the installed package: demonstrations, benchmarks
and measurement harnesses a maintainer runs by hand. Anything an operator needs is a CLI command
(`enzyme-x …`) or a `make` target instead; nothing here is imported at runtime.

| Script | What it does | Needs |
|---|---|---|
| `demo_offline.py` | Phase 1 research workflow end to end, offline fixtures only | nothing |
| `end_to_end_example.py` | Research loop demonstration (plan → verify → promote) | nothing beyond core |
| `baseline_evaluation.py` | Baseline scientific evaluation of the research pipeline | core + `prediction` extra |
| `multimodal_ablation.py` | Representation ablation over a built dataset | `prediction`, `protein` |
| `tpa_forensics.py` | Dataset forensics (leakage, duplicates, unit sanity) | `prediction` |
| `perf_baseline.py` | Reproducible performance measurements (feeds `docs/production/performance-baseline.md`) | nothing beyond core |
| `gpu_embedding_benchmark.py` | Real-GPU embedding benchmark — **unverified**: no GPU was available when it was written | CUDA GPU + `protein` |
| `kaggle_t4_run.py` | Driver for the staged Kaggle 2×T4 run (`notebooks/kaggle_enzyme_x_t4.ipynb`) | Kaggle environment |
| `generate_sbom.py` | CycloneDX SBOM for the installed environment | `cyclonedx-bom` |

Rules for adding one here:

1. It must be runnable from a clean checkout with the documented extras, with no hidden state
   outside `ENZYME_X_DATA_DIR`.
2. Its docstring must say what it needs and what it does **not** prove — benchmarks in particular.
3. If it becomes something an operator needs, promote it to a CLI command and delete the script.

Two related directories are documentation, not code: `hpc/` (schedulers, configs, manifests for
real GPU/Slurm runs) and `reproducibility/` (the captured manifest of one Kaggle run, kept as an
audit trail rather than a working example).
