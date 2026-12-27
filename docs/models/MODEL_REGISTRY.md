# Model Registry

Single source of truth: `src/enzyme_x/model_zoo/registry.py`
(`MODEL_REGISTRY`, `probe_model()`, `create_adapter()`).
Live view: `probe_model(key)` reports modules/executables found locally
without downloading anything.

## Statuses

- **implemented** — adapter exists; exercised in CI (fixture/mock where noted).
- **implemented-gated** — adapter code exists; needs external package/
  weights/GPU/licence confirmation absent here; fails loudly, never fakes.
- **evaluated-not-integrated** — researched and carded; deliberately no
  adapter (reason recorded on the card). No placeholder integration exists.

## Representation models

| Key | Model | Status | Notes |
|---|---|---|---|
| `esm2` / `esm2-8m/35m/150m/650m/3b` | ESM-2 (HF) | implemented | Existing adapters; each checkpoint its own embedding space |
| `prot_t5` | ProtT5-XL | implemented | Existing adapter; CPU-heavy |
| `saprot`, `saprot-35m` | SaProt | implemented | Requires Foldseek 3Di tokens; refuses sequence-only |
| `fixture-test` | fixture double | implemented | Test/demo only, labelled non-scientific |
| `esmc-300m/600m/6b` | ESM C | implemented-gated | `model_zoo/esmc.py`; needs Biohub `esm` pkg + GPU (600M/6B) |
| `esm3-sm-open` | ESM3 SM open | evaluated-not-integrated | Generative API not verifiable here; licence conflict (register doc) |
| `amplify` | AMPLIFY | evaluated-not-integrated | No confirmed permissive checkpoint; BioNeMo NIM = future path |

## Structure / interaction

| Key | Model | Status |
|---|---|---|
| `openfold3` | OpenFold3 | implemented (existing subprocess runner) |
| `boltz2` | Boltz-2 | implemented (existing runner; affinity = hypothesis) |
| `esmfold2`, `esmfold2-fast` | ESMFold2/2.1 (Biohub) | gated / evaluated — needs `esm` + GPU; runner after smoke run |
| `alphafold3` | AlphaFold 3 official | evaluated-not-integrated (weight terms) |
| `chai1` | Chai-1 | evaluated-not-integrated |

## Design / dynamics (isolated tracks, never default pipeline)

`rfdiffusion`, `rfd4-proteina`, `proteinmpnn`, `ligandmpnn`,
`molecular-dynamics` — all evaluated-not-integrated; see
`docs/science/STRUCTURAL_ANALYSIS.md`. Outputs, if ever enabled, are
COMPUTATIONAL/HYPOTHESIS class and never synthesis instructions.

## Interface contract (representation adapters)

`load()`, `embed_sequence()`, `embed_batch()`, `model_metadata()`,
`close()` — plus provenance (model id, resolved revision, licence,
limitations) recorded in every artifact. Optional dependencies stay in
extras; the core package never imports torch/transformers at module load.
