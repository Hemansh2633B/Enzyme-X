# Model Registry (Sprint 2/3)

Single source of truth: `enzyme_x.model_zoo.registry` (`MODEL_REGISTRY`),
queried live via `enzyme-x models list|show|probe` or
`GET /api/v1/models/registry` / `GET /api/v1/models/{key}`. This page is a
snapshot generated from that registry on 2026-12-27 — regenerate with
`models probe` rather than trusting the snapshot. Probes never download
weights and never read secret values (presence booleans only).

## Statuses

- `implemented` — adapter/runner exists and is exercised in CI (mock/fixture
  where real weights are unavailable).
- `implemented-gated` — code complete; needs an optional package, binary,
  weights, licence-gated access, provider configuration, or GPU. Use fails
  loudly with install guidance.
- `evaluated-not-integrated` — researched and carded; deliberately not wired.
  `create_adapter` refuses.
- `api-only` — reachable only through a configured provider (BioNeMo NIM);
  no local checkpoint is integrated.

## Cards

| Key | Family | Status | Ready here* | Code licence | Weights licence |
|---|---|---|---|---|---|
| `esm3-open` | design | implemented-gated | no | MIT (Biohub/esm package) | MIT (esm3-open open weights) |
| `ligandmpnn` | design | evaluated-not-integrated | no | — | — |
| `proteinmpnn` | design | evaluated-not-integrated | no | — | — |
| `rfd4-proteina` | design | evaluated-not-integrated | no | — | — |
| `rfdiffusion` | design | evaluated-not-integrated | no | — | — |
| `molecular-dynamics` | dynamics | evaluated-not-integrated | no | — | — |
| `boltz2` | interaction | implemented | no | MIT | MIT |
| `chai1` | interaction | implemented-gated | no | Apache-2.0 (chaidiscovery/chai-lab) | Apache-2.0 (weights distributed with the package) |
| `bionemo-esm1nv` | provider | api-only | no | — | — |
| `bionemo-esm2` | provider | api-only | no | — | — |
| `amplify` | representation | evaluated-not-integrated | no | — | — |
| `esm2` | representation | implemented | no | MIT | MIT |
| `esm2-150m` | representation | implemented | no | MIT | MIT |
| `esm2-35m` | representation | implemented | no | MIT | MIT |
| `esm2-3b` | representation | implemented | no | MIT | MIT |
| `esm2-650m` | representation | implemented | no | MIT | MIT |
| `esm2-8m` | representation | implemented | no | MIT | MIT |
| `esm3-sm-open` | representation | evaluated-not-integrated | no | MIT (Biohub/esm package) | Conflicting: Biohub card researched as MIT/ungated; EvolutionaryScale original carries Cambrian non-commercial agreement — verify before any use |
| `esmc-300m` | representation | implemented-gated | no | MIT (Biohub/esm) | MIT (biohub/* Hugging Face checkpoint) |
| `esmc-600m` | representation | implemented-gated | no | MIT (Biohub/esm) | MIT (biohub/* Hugging Face checkpoint) |
| `esmc-6b` | representation | implemented-gated | no | MIT (Biohub/esm) | MIT (biohub/* Hugging Face checkpoint) |
| `fixture-test` | representation | implemented | yes | not-applicable-test-fixture | not-applicable-test-fixture |
| `prot_t5` | representation | implemented | no | Apache-2.0 | Apache-2.0 |
| `saprot` | representation | implemented | no | MIT | MIT |
| `saprot-35m` | representation | implemented | no | MIT | MIT |
| `alphafold3` | structure | implemented-gated | no | Apache-2.0 (google-deepmind/alphafold3) | AlphaFold 3 Model Parameters Terms of Use — request-gated, non-commercial research use; never bundled/redistributed by Enzyme-X |
| `esmfold` | structure | evaluated-not-integrated | no | — | — |
| `esmfold2` | structure | implemented-gated | no | MIT (Biohub/esm) | MIT (biohub/ESMFold2 checkpoint) |
| `esmfold2-fast` | structure | implemented-gated | no | MIT (Biohub/esm) | MIT (biohub/ESMFold2-Fast checkpoint) |
| `openfold3` | structure | implemented | no | Apache-2.0 | Apache-2.0 (weights distributed with setup_openfold) |
| `dssp` | tool | implemented-gated | no | GPL-3.0 (cmbi/dssp) | n/a (tool) |
| `foldseek` | tool | implemented-gated | no | GPL-3.0 (steineggerlab/foldseek) | n/a (tool) |
| `freesasa` | tool | implemented-gated | no | MIT (FreeSASA/freesasa) | n/a (tool) |
| `hmmer` | tool | implemented-gated | no | HMMER licence (BSD-style; EddyRivasLab/hmmer) | n/a (tool) |
| `interproscan` | tool | implemented-gated | no | Apache-2.0 (interproscan; member databases have own terms) | n/a (tool) |
| `mmseqs2` | tool | implemented | no | MIT | n/a (tool) |

\* "Ready here" is this development sandbox (no GPU, no torch/esm packages,
no HPC binaries, Hugging Face unreachable). It is an environment statement,
not a code-quality statement: gated adapters become ready when their
documented prerequisites are provisioned (see MODEL_INSTALLATION.md).

## Typed interfaces

| Capability | Interface | Implementations |
|---|---|---|
| Embeddings | `ProteinEmbeddingModel` (`embed_sequence`/`embed_batch`/`load`/`model_metadata`) | ESM-2, ProtT5, SaProt, fixture (protein_intelligence); ESMC, ESM3-open, BioNeMo provider (model_zoo) |
| Structure prediction | `StructurePredictionAdapter.predict(StructurePredictionRequest) -> StructurePredictionResult` | ESMFold2/-Fast, AlphaFold3 (model_zoo); OpenFold3 (protein_intelligence runner, DB-bound) |
| Interactions | DB-bound runners registering hypotheses | Boltz-2 (protein_intelligence), Chai-1 (model_zoo adapter + runner) |
| Generative design | `ESM3Adapter.generate` (hypotheses only) | ESM3-open |
| External tools | `structures/tools.py` runners + parsers | MMseqs2, Foldseek, DSSP, FreeSASA, HMMER, InterProScan |

Cache identity is content-addressed (see
FOUNDATION_MODEL_ARCHITECTURE.md): embeddings key on sequence SHA-256 +
model/tokenizer revision + layer + pooling + windowing + precision;
structures additionally on generation settings, input/MSA/template
checksums and seeds. Different checkpoints are never mixed.
