# ESM-2 integration

Adapter: `enzyme_x.protein_intelligence.embeddings.esm2.ESM2Adapter`.
Default checkpoint: `facebook/esm2_t6_8M_UR50D` (ESM-2 8M, 6 layers,
torch/transformers via the optional `protein` extra).

## Loading rules (hard requirements)

- **Lazy**: constructing the adapter downloads/loads nothing.
- **`trust_remote_code=False` always** — weights + config only.
- **No auto-download in tests/CI**: CI injects a tiny locally-built
  `EsmModel` via `ESM2Adapter.with_components(model, tokenizer)`; the
  pinned-revision path is exercised with monkeypatched
  `AutoModel`/`AutoTokenizer.from_pretrained`.
- **Resolved revision is recorded** on every embedding: the adapter reads
  the checkpoint's commit hash when available, else the configured
  revision, else `"unresolved"` (surfaced in metadata, never hidden).
- Missing `torch`/`transformers` → `ModelNotInstalledError` with the exact
  install command (`uv sync --extra protein`).

## Configuration

`EmbeddingModelConfig` (env-backed via `Settings`, prefix
`ENZYME_X_PROTEIN_*`): `model_name`, `model_id`, `revision`, `device`
(`auto|cpu|cuda…`), `dtype` (`auto|float32|float16|bfloat16`),
`batch_size` (default 4), `max_residues_per_window` (default 1000),
`window_overlap` (default 128), `pooling` (`mean|max`, default mean),
`layer` (default: final hidden layer), `save_residue_embeddings`
(default false), `local_files_only` (default false), `cache_dir`
(`data/derived/models`).

Check configuration without loading anything:

```bash
enzyme-x embeddings info
enzyme-x doctor --check-protein-models   # presence checks only, no downloads
```

Recommended production pattern: first run with
`ENZYME_X_PROTEIN_LOCAL_FILES_ONLY=false` (downloads + resolves revision),
then pin `ENZYME_X_PROTEIN_MODEL_REVISION` and switch to local-only.

## Pooling semantics

Residue tokens are selected by slicing off the BOS token (index 0) and
taking exactly `len(sequence)` residue positions — EOS and padding tokens
are excluded by construction, and attention-masked padding cannot leak
into pooled values (verified by test: padded-batch vs single-sequence
results match). Hidden size is read dynamically from the loaded model
config; pooled dimension is never hard-coded. `layer=None` uses the final
hidden state; an explicit layer index is bounds-checked.

## Long sequences

Single-window capacity = min(configured max residues, tokenizer
`model_max_length − 2` (BOS/EOS), model `max_position_embeddings − 2`).
Longer proteins use overlapping windows (see `embeddings.md`); the result
records `is_chunked=true` and every window boundary. A chunked embedding
is **not** claimed to equal a hypothetical full-length forward pass.

## Failures

- CUDA requested but unavailable → `ModelLoadError` at load time.
- GPU OOM during inference → cache cleared, `ModelInferenceError` advising
  smaller batch/CPU; batch mode falls back per-sequence so one bad record
  never poisons a batch.
- Load failure → `ModelLoadError` with a local-files-only hint when gated.

## Licence & citation

ESM-2 weights: MIT licence (Meta). Citation: Lin, Z. et al.
"Evolutionary-scale prediction of atomic-level protein structure with a
language model." *Science* (2023). These are recorded in every embedding's
model metadata.
