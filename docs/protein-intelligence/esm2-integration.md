# ESM-2 integration

Adapter: `enzyme_x.protein_intelligence.embeddings.esm2.ESM2Adapter`.
Default checkpoint: `facebook/esm2_t33_650M_UR50D` (ESM-2 flagship —
650M parameters, 33 layers, 1280-dim; torch/transformers via the optional
`protein` extra). All ESM-2 sizes are registered (see
`model-registry.md`):

| Registry name | Checkpoint | Layers | Dim | Approx. fp32 weights |
|---|---|---|---|---|
| `esm2` (default) | `esm2_t33_650M_UR50D` | 33 | 1280 | ~2.6 GB |
| `esm2-150m` | `esm2_t30_150M_UR50D` | 30 | 640 | ~600 MB |
| `esm2-35m` | `esm2_t12_35M_UR50D` | 12 | 480 | ~140 MB |
| `esm2-8m` | `esm2_t6_8M_UR50D` | 6 | 320 | ~30 MB |
| `esm2-3b` | `esm2_t36_3B_UR50D` | 36 | 2560 | ~12 GB (GPU-class) |

**Sizing guidance.** The 650M default gives the strongest general-purpose
ESM-2 representations and fits comfortably on a free-tier GPU (e.g.
Kaggle/Colab T4, fp16). On CPU it runs correctly but slowly — keep
`batch_size` small (1–4) and prefer `esm2-150m`/`esm2-35m` for large CPU
batches or quick smoke tests; `esm2-8m` is the CI-friendly choice. The 3B
checkpoint needs datacenter-class GPU memory and is registered for
completeness.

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
To use a non-default size: `enzyme-x embeddings generate <id>
--model-name esm2-150m`, or set `ENZYME_X_PROTEIN_MODEL_ID` (generic
`esm2` name). Embeddings from different sizes are never mixed — each has
its own cache namespace.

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
- GPU/CPU OOM during inference → cache cleared where applicable,
  `ModelInferenceError` advising smaller batch/CPU; batch mode falls back
  per-sequence so one bad record never poisons a batch. For the 650M/3B
  checkpoints, ensure free RAM/VRAM ≥ ~2× the fp32 weight size (activations
  add more, especially for long sequences).
- Load failure → `ModelLoadError` with a local-files-only hint when gated.

## Licence & citation

ESM-2 weights: MIT licence (Meta). Citation: Lin, Z. et al.
"Evolutionary-scale prediction of atomic-level protein structure with a
language model." *Science* (2023). These are recorded in every embedding's
model metadata.
