# Kaggle 2026-12-27 reproducibility package (Sprint 8)

This directory is an **inventory**, not a copy of the run outputs.
Sprint 8 searched the repository for the Kaggle artifacts
(`kaggle_summary.json`, `benchmark_suite.json`, dataset/training/
embedding artifacts, DB): **none are present** (`manifest.json` →
`artifact_inventory`). The numbers in
`docs/science/ENZYME_X_EVIDENCE_STATUS.md` are the session's reported
values with execution/run/benchmark IDs and checksums, transcribed
via PR #20/#21. Nothing here was reconstructed or fabricated.
Database files, datasets, and model weights must never be committed.

## Regenerate the run on a networked GPU host

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X && cd Enzyme-X
pip install -e . --no-deps   # Kaggle: reuse preinstalled torch
export ENZYME_X_DATA_DIR=/path/to/data
export ENZYME_X_DATABASE_URL=sqlite:///$ENZYME_X_DATA_DIR/enzyme_x.db
export ENZYME_X_RESULTS_DIR=/path/to/results
enzyme-x init
python scripts/kaggle_t4_run.py --stage 2
python scripts/kaggle_t4_run.py --stage 3   # PAZy sync + UniProt skip noted; ESM2 embeddings
python scripts/kaggle_t4_run.py --stage 4 --target tpa_release
python scripts/tpa_forensics.py --target tpa_release --out tpa_forensics_report.json
python scripts/kaggle_t4_run.py --stage 5 --target tpa_release
python scripts/kaggle_t4_run.py --stage 6 --target tpa_release
python scripts/gpu_embedding_benchmark.py --all --device cuda:0 --out gpu0.json
```

Representation grid (the experiment the historical run did not do):
see `docs/science/REPRESENTATION_EXPERIMENTS.md` §3 — rebuild the
dataset with `--embedding-model`, then train arms A–G under
`combined_strict` before any locked-test evaluation.
