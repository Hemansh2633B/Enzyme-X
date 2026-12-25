# Embeddings: windowing, cache, and batches

Modules: `embeddings.windowing`, `embeddings.store`, `embeddings.base`,
`embeddings.config`, service methods `generate_embedding` /
`generate_embeddings_batch`.

## Overlapping windows (no silent truncation)

`compute_windows(length, max_residues, overlap)` returns `(start, end)`
residue ranges that cover `[0, length)` completely. `ResidueAccumulator`
reconstructs a per-residue matrix by **averaging** vectors where windows
overlap — residues are never double-counted and never dropped or
replaced. Window boundaries are stored with every embedding; the pooled
vector of a chunked embedding is the mean over the reconstructed residue
matrix. See `esm2-integration.md` for capacity rules.

## Content-addressed cache

Cache identity components: sequence SHA-256, model id + resolved revision,
tokenizer id + resolved revision, layer, pooling, windowing parameters,
dtype. The SHA-256 of this component map is the `cache_key`:

- Same key + artifact present → **reused** (no recompute).
- `force=True` → recompute and refresh the same row/artifact in place.
- Different revision/layer/pooling/windowing/dtype → new entry; old
  entries are retained (embeddings are versioned, never overwritten
  across configurations).

## Artifact layout

```
data/derived/embeddings/<model_name>/<<resolved_revision>|unresolved>/<sequence_sha256>/
    pooled.npy            float32 pooled vector (allow_pickle=False on load)
    residue_embeddings.npy  only when save_residue_embeddings=true
    metadata.json         checksums, windows, config, software versions
```

Writes are atomic (temp file + rename). The database stores relative
path + SHA-256 checksum + full configuration/metadata JSON — never the
array bytes themselves.

## Residue embeddings are opt-in

Off by default (they are ~length×dimension floats). Enable with
`ENZYME_X_PROTEIN_SAVE_RESIDUE_EMBEDDINGS=true` or `--save-residue` config
in code. Residue-level outputs are labelled as model representations, not
annotations of function.

## Batch generation (resumable, failure-isolated)

`generate_embeddings_batch(identifiers)`:

1. Creates a `model_executions` row (`queued → running → completed|partial|failed`).
2. Embeds one record at a time; each success/failure is logged to the
   execution row and committed immediately — interrupting a run loses only
   the in-flight record.
3. Re-running reuses every completed embedding (cache hits), so batches
   are resumable by simply re-invoking them.
4. Per-record failures (unknown protein, invalid sequence, inference
   error) are isolated and reported; the batch continues.

CLI: `enzyme-x embeddings models|info|generate|status`.
API: `POST /embeddings/generate` returns `202` with an execution id and
runs in a background task; poll `GET /model-executions`.
