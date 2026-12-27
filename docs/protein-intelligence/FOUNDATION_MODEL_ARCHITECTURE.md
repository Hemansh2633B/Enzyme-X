# Foundation Model Architecture (Sprint 2/3)

Enzyme-X treats every external model as an untrusted-but-typed component:
uniform interfaces, explicit gating, complete provenance, and
content-addressed caching. Nothing about a model's outputs is trusted by
default — not its availability, not its confidence values, not its licence.

## Layers

```
CLI / API ──► protein_intelligence services (DB registration, provenance rows)
                 │
                 ├── embeddings: ProteinEmbeddingModel adapters + batch engine
                 ├── structure_prediction: OpenFold3 / ESMFold2 / AF3 runners
                 ├── interactions: Boltz-2 / Chai-1 hypothesis runners
                 └── structures: tools (Foldseek/DSSP/FreeSASA/HMMER…), feature engine, search
model_zoo (typed cards + adapters + providers + storage)
                 │
                 └── upstream package / binary / HTTP NIM (only when provisioned)
```

`model_zoo` holds **pure inference adapters** (no DB): `ESMCAdapter`,
`ESM3Adapter`, `ESMFold2Adapter`, `AlphaFold3Adapter`, `Chai1Adapter`,
`BioNeMoProvider`, plus existing-style embedding adapters remain in
`protein_intelligence/embeddings` (ESM-2/ProtT5/SaProt). The DB-bound
runners in `protein_intelligence` own registration; zoo adapters own the
upstream call. `create_adapter()` in the registry is the single
construction entry point and refuses `evaluated-not-integrated` models.

## Typed interfaces

- **Embeddings**: `load() -> ModelMetadata`, `embed_sequence`,
  `embed_batch`, `model_metadata`, `close`. Adapters load lazily, never
  truncate (overlapping windows), and expose resolved revision/device/dtype.
- **Structures**: `StructurePredictionRequest` (entities: protein/DNA/RNA/
  ligand by CCD or SMILES; seeds; diffusion/recycle parameters; optional
  MSA) → `StructurePredictionResult` (coordinates, pLDDT/pTM/ipTM or
  ranking scores, provenance dict). Subprocess adapters (AF3) accept a
  `work_dir` kwarg; in-process adapters reject unknown options loudly
  rather than dropping them.
- **Interactions**: runners register predicted complex structures +
  execution rows; engine is explicit (`boltz2` default, `chai1` optional).
- **Providers**: `ProteinEmbeddingModel` implemented over HTTP with
  env-based auth; transport injectable for tests.

## Provenance (every run)

Each execution/feature-set record carries: model key/id, resolved revision,
checkpoint checksum when known, software versions (python/numpy/torch/… as
installed), hardware summary, full configuration (device, precision, layer,
pooling, windowing, seeds, prompts/inputs), timestamps, warnings, and
confidence scalars under engine-specific names. See
`model_zoo/provenance.py:build_provenance`. Evidence class is stamped:
embeddings/structures/interactions = `computational_prediction`;
ESM3 generations = `generated_hypothesis`; only stored measurements are
`experimental`.

## Cache identity (never mix revisions)

- **Embeddings**: SHA-256 over canonical JSON of {sequence SHA-256, model
  id, model revision, tokenizer revision, layer, pooling, window size +
  overlap, precision (+ SaProt token digest when applicable)}. Artifacts
  live under `derived/embeddings/<model>/<revision>/<seq_sha>/` with atomic
  writes; DB rows key on the same identity (unique constraint).
- **Structures**: SHA-256 over {sequence SHA-256, model id + revision,
  generation settings, MSA/template/input checksums, seeds}. A new
  checkpoint or setting yields a new key and a new registered structure —
  old predictions are never overwritten (atomic write refuses differing
  bytes at an existing path).
- **Structural features**: per-structure schema versions
  (`structural-features-v1:<source>:<checksum-prefix>`) keep experimental
  and predicted feature sets in distinct rows.

Reuse is exact: cache hits require the artifact file to exist with matching
checksum; force-recompute refreshes the same identity's row in place.

## Batched inference

The service batch path resolves/validates/cache-checks everything first,
then embeds all misses through `embeddings/batch.py`: length-bucketed
`adapter.embed_batch` calls, bucket-failure fallback to per-item calls,
per-record error isolation, input order preserved. SaProt retains its
legacy sequential path (per-protein 3Di-token config changes cache identity
per item). HPC sharding (Phase 7) composes underneath unchanged.

## Failure philosophy

Missing package/binary/weights/credentials/config → `ModelNotInstalledError`
with provisioning guidance (or `DataValidationError` for bad requests).
Malformed upstream output → `ModelInferenceError`. Partial batch failures
are recorded per record; partial successes persist (status `partial`).
No code path fabricates values, substitutes a different model silently, or
downgrades an error to a warning — except structural-feature *tool layers*
(DSSP/FreeSASA), where an unavailable optional binary degrades to a
recorded warning while core coordinate-derived features still compute
(the request was explicitly optional via `--dssp/--freesasa` flags).
