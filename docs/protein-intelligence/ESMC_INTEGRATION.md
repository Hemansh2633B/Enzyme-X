# ESMC Integration

ESMC (Biohub) is integrated as three registry checkpoints —
`esmc-300m` (960d/30L), `esmc-600m` (1152d/36L), `esmc-6b` (2560d/80L),
2048-token context — through the Biohub `esm` Python package. Code and
`biohub/ESMC-*` weights are MIT (verified 2026-12-27; see
MODEL_LICENSING_REGISTER.md). The adapter is *implemented-gated*: it is
unit-tested against a faithful fake of the documented upstream API and has
not yet run real weights in the Enzyme-X development sandbox (no package,
no GPU, Hugging Face unreachable).

## Entry points (in preference order)

1. **Biohub HF path** (primary): `esm.models.esmc.EsmcForMaskedLM
   .from_pretrained("biohub/ESMC-300M", device=..., revision=...)` +
   `EsmcTokenizer`, called with `output_hidden_states=True`. Supports true
   padded batching and arbitrary layer selection.
2. **Legacy SDK path** (fallback): `ESMC.from_pretrained("esmc_300m")` with
   the per-sequence `encode`/`tokenize` API retained from the Phase 3
   adapter, for older installs.

If the installed `esm` package exposes neither, loading fails with
`ModelInferenceError` naming the missing API — version skew is surfaced,
never papered over.

## Behaviour contract

- **Lazy load**: construction performs no imports/downloads; `load()` is
  idempotent and resolves device (`auto` → CUDA if available else CPU;
  explicit `cpu/cuda/cuda:N` honoured) and records revision best-effort
  (`model.revision` → HF `_name_or_path`).
- **Windowing**: single-window capacity is `min(config, 2046)` residues
  (2048 context − BOS/EOS). Longer sequences use overlapping windows
  (`compute_windows`) reconstructed by residue-mean accumulation — never
  truncation, overlaps never double-counted. `is_chunked` and
  `window_boundaries` are recorded in metadata/results.
- **Layers**: `config.layer=None` → final hidden state (`layer_index` =
  layer count, matching the pre-existing convention); explicit layer is
  range-checked against returned hidden states.
- **Pooling**: mean (default) or max over residue vectors; pooling is part
  of cache identity.
- **Batching**: length-bucketed padded batches on the HF path (one forward
  per bucket), per-sequence fallback on any batch failure; long sequences
  always take the windowed path. Input order preserved.
- **Special tokens**: residue rows are `hidden[1 : 1+len]` (BOS/EOS
  stripped, padding excluded) — verified by fake-module tests at multiple
  lengths and batch shapes.

## Configuration

```bash
# settings (env) or EmbeddingModelConfig overrides
ENZYME_X_ESMC_MODEL_ID=biohub/ESMC-300M
ENZYME_X_ESMC_REVISION=<commit-sha>        # pin for reproducibility
enzyme-x embeddings generate <id> --model-name esmc-300m --device cpu
enzyme-x embeddings generate <id> --model-name esmc-6b --device cuda --dtype bfloat16
```

`--model-name esmc-*` routes through the model zoo (`_make_adapter`);
embeddings land in the standard Phase 2 store with model-zoo provenance,
cache-keyed by revision+layer+pooling+windowing+precision.

## Resources (upstream-scale guidance)

300M: CPU-feasible (seconds for short sequences), ~1–2 GB. 600M: GPU ~4 GB.
6B: ~25 GB weights, GPU/multi-GPU territory (also the ESMFold2 trunk).
Long-sequence windowing multiplies compute linearly; the HPC planner
(`hpc/planning.py`) already accounts residues when sharding.

## Status & next step to "real-inference-tested"

Provision `pip install 'esm>=3'` in an isolated env on a GPU host, run
`models probe esmc-300m`, embed one public sequence, and confirm the
persisted execution carries the resolved revision. Until then the card
stays `implemented-gated` / `verified_here=false` — deliberately.
