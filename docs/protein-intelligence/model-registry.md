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
| `esm2` | `ESM2Adapter` (HF Transformers) | `facebook/esm2_t6_8M_UR50D` | protein language model |
| `fixture-test` | `FixtureEmbeddingModel` | `enzyme-x/fixture-test-v0` | **test fixture only** |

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
