# Model registry

Module: `enzyme_x.protein_intelligence.embeddings.registry`.

The registry is the single namespace mapping a model *name* to its
implementation, default checkpoint, licence, and citation. Each model
keeps an independent namespace: embeddings from different models are never
mixed, and cache keys include the identity chain, so cross-model collision
is impossible by construction.

## Registered models

| Name | Implementation | Default checkpoint | Type |
|---|---|---|---|
| `esm2` | `ESM2Adapter` (HF Transformers) | `facebook/esm2_t33_650M_UR50D` (default; follows settings) | protein language model |
| `esm2-650m` | `ESM2Adapter` | `facebook/esm2_t33_650M_UR50D` (33 layers, 1280-dim) | protein language model |
| `esm2-150m` | `ESM2Adapter` | `facebook/esm2_t30_150M_UR50D` (30 layers, 640-dim) | protein language model |
| `esm2-35m` | `ESM2Adapter` | `facebook/esm2_t12_35M_UR50D` (12 layers, 480-dim) | protein language model |
| `esm2-8m` | `ESM2Adapter` | `facebook/esm2_t6_8M_UR50D` (6 layers, 320-dim) | protein language model |
| `esm2-3b` | `ESM2Adapter` | `facebook/esm2_t36_3B_UR50D` (36 layers, 2560-dim) | protein language model |
| `fixture-test` | `FixtureEmbeddingModel` | `enzyme-x/fixture-test-v0` | **test fixture only** |

Each ESM-2 size is a distinct namespace: embeddings from different
checkpoints live in different embedding spaces and are never mixed (the
content-addressed cache keys on the exact checkpoint id). Selecting a
variant — by name (`--model-name esm2-150m`) or by full checkpoint id —
pins that checkpoint; the generic `esm2` name follows
`ENZYME_X_PROTEIN_MODEL_ID` (default: the 650M flagship).

`enzyme-x embeddings models` lists the registry without loading anything.

## The fixture model

`fixture-test` is a deterministic procedural test double (SHA-256-seeded
vectors, dimension 16) used by CI, tests, and offline demos. Its metadata
is labelled `model_type="test_fixture"` with explicit limitations
("TEST FIXTURE ONLY … not protein language model embeddings. Never use for
scientific inference"). It exists so the full pipeline — windowing, cache,
batching, exports, API, CLI — is testable offline on CPU with no downloads.

## Adding a model later (Phase 3+ guidance)

Implement `ProteinEmbeddingModel` (`load`, `embed_sequence`,
`embed_batch`, `model_metadata`, `close`), register its definition, and
give it its own `model_name`. The service, cache, API, and CLI pick it up
by name — no schema migration needed because model identity is data, not
columns. Until then, unknown names fail fast with the available list.

## Model metadata contract

Every loaded model yields `ModelMetadata`: model/tokenizer ids and
resolved revisions, licence, citation, hidden size, layer count,
single-window capacity, device, dtype, type, and limitations. This record
is persisted verbatim on each embedding row and artifact.
