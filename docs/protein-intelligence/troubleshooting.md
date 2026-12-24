# Protein intelligence troubleshooting

## "PyTorch is not installed" / `ModelNotInstalledError`

Install the optional extra (CPU build is fine):

```bash
uv sync --extra protein
```

The base install deliberately excludes torch; `enzyme-x doctor
--check-protein-models` shows what is present without downloading anything.

## Model download fails / hangs / is blocked

1. First-ever generation downloads `facebook/esm2_t6_8M_UR50D` (~30 MB)
   into `data/derived/models`. Check connectivity to Hugging Face.
2. For offline/cluster use: download once on a connected machine, copy the
   cache, then set `ENZYME_X_PROTEIN_LOCAL_FILES_ONLY=true` (and pin
   `ENZYME_X_PROTEIN_MODEL_REVISION` to the resolved commit for full
   reproducibility).
3. `ModelLoadError … local-files-only mode` means the cache was empty —
   either populate it or unset local-only for one run.

## GPU: "CUDA requested but not available" / OOM

- `ENZYME_X_PROTEIN_DEVICE` accepts `auto` (default), `cpu`, `cuda`,
  `cuda:0`, … `auto` picks CUDA only when present.
- OOM mid-batch raises a structured `ModelInferenceError` and falls back
  per-sequence; reduce `ENZYME_X_PROTEIN_BATCH_SIZE` or use CPU. The 8M
  checkpoint is small — CPU is a perfectly good default.

## Embeddings seem missing after `generate`

- Check `enzyme-x embeddings status --protein <id>`: the execution row
  shows success/failed counts with per-record errors in its log.
- Artifacts live under `data/derived/embeddings/…`; the DB row stores the
  relative path. If you moved the data dir, move the whole `derived/`
  tree with it.
- A *different* revision/pooling/layer intentionally creates a *new*
  entry — list all rows for the protein rather than expecting one.

## Structure download/analyze errors

- `no downloaded coordinate file` → run `structures download` first.
- `coordinate file missing on disk` → the DB row exists but the derived
  artifact was deleted/moved; re-run download (idempotent).
- Parse failures raise `StructureError` with the Biopython message;
  truncated/corrupt downloads should be deleted from
  `data/derived/structures/<source>/<id>/` and re-downloaded.
- AlphaFold entry not found → the protein may lack a UniProt accession;
  predictions are keyed by accession.

## Biopython missing → descriptor nulls

ProtParam descriptors (molecular weight, pI, gravy, …) are `null` with an
explanatory note when Biopython is absent or the sequence contains
ambiguous residues. `uv sync --extra structure` enables them. Composition
descriptors always compute.

## Tests failing on model download

CI/tests never download: ESM-2 adapter tests inject a tiny local model,
and pipeline tests use `--model-name fixture-test`. If a test tries the
network, `local_files_only` gating or a missing monkeypatch is the usual
cause — check `tests/unit/test_embeddings.py`.

## Where things live

| What | Where |
|---|---|
| Model weights cache | `data/derived/models` |
| Embedding artifacts | `data/derived/embeddings/<model>/<revision>/<sha256>/` |
| Structure files | `data/derived/structures/<source>/<id>/<version>/` |
| Feature artifacts | `data/derived/feature_sets/<sha256>/` |
| Execution logs | `model_executions` table (`log` JSON) |
