# Enzyme-X HPC layout

- `configs/` — cpu / single_gpu / multi_gpu / multi_node profiles
- `schedulers/slurm|local/` — submission templates (one task = one shard)
- `containers/apptainer/` — Apptainer definition (Docker not assumed)
- `workflows/` — Snakemake staging + end-to-end example is in scripts/
- `benchmarks/` — throughput / scaling / memory / gpu_monitor (run with PYTHONPATH=src)
- `manifests/` — sealed example manifests
- `reports/` — generated outputs (not source-controlled results)
- Engine: `src/enzyme_x/hpc/` (discovery, planning, worker, manifests)

See docs/hpc/EXECUTION_GUIDE.md.
