# Foundation Model Comparison (representation + generative)

Scope note: this compares *what each model is and how Enzyme-X uses it* —
dimensions, context, access, licences, operational fit. It deliberately
contains **no benchmark scores**: Enzyme-X has not run a controlled
comparison on eligible experimental data (none exists in this deployment;
see FEATURE_ABLATION.md / REPRESENTATION_BENCHMARKS.md). Upstream-reported
strengths are labelled as upstream claims, not Enzyme-X measurements.

## Lineup in Enzyme-X

| Model | Role in Enzyme-X | Params | Hidden | Layers | Context | Access | Code / weights licence |
|---|---|---|---|---|---|---|---|
| ESM-2 (8M…15B; flagship 650M) | Default representation baseline (pre-existing) | 8M–15B | 320–5120 by size | 6–48 | 1024 (+windows) | Local HF | MIT / MIT |
| ProtT5-XL | Heterogeneous PLM baseline (pre-existing) | ~3B | 1024 | 24/24 | 1024 (token-space) | Local HF | Apache-2.0 / Apache-2.0 |
| SaProt-650M | Structure-aware tokens (3Di) when tokens supplied (pre-existing) | 650M | 1280 | 33 | 1024 | Local HF | MIT / MIT |
| ESMC-300M | New-generation language model; CPU-feasible flagship-small | 300M | 960 | 30 | 2048 tokens | Local (`esm` pkg) | MIT / MIT (Biohub) |
| ESMC-600M | Mid-size ESMC | 600M | 1152 | 36 | 2048 | Local (`esm` pkg) | MIT / MIT (Biohub) |
| ESMC-6B | Frontier ESMC; also ESMFold2 trunk | 6B | 2560 | 80 | 2048 | Local (`esm` pkg) | MIT / MIT (Biohub) |
| ESM3-open | Generative multimodal (design hypotheses + embeddings) | 1.4B-class open variant | — | — | — | Local (`esm` pkg) | MIT / MIT |
| BioNeMo ESM-2 / ESM1nv NIMs | Remote provider embeddings | deployment-defined | deployment-defined | — | ≤1024 typical | HTTP provider | NVIDIA service terms |
| AMPLIFY | — | — | — | — | — | — | Evaluated-not-integrated |

## How they differ operationally

- **Embedding extraction**: all local PLMs expose per-residue hidden states;
  Enzyme-X pools (mean/max) over windows that cover the full sequence
  (overlapping windows for >capacity; never truncation). Layer selection is
  part of cache identity — embeddings from different layers/checkpoints are
  different datasets and are never mixed.
- **Batching**: ESM-2 buckets by length with per-item fallback; ESMC batches
  with right-padding on the HF path; the service-level engine buckets
  cache-misses by length for every adapter and isolates failures per record.
- **ESM3 is generative first**: its sequence-track completions are labelled
  `generated_hypothesis` and are inadmissible as training labels or
  measurements. Its embeddings (via `forward_and_sample(...,
  return_per_residue_embeddings=True)`) are ordinary computed features.
- **SaProt** is the only adapter consuming structural tokens (3Di); when
  tokens are missing it refuses rather than silently falling back to
  sequence-only (pre-existing safety behaviour, preserved).
- **Providers vs local**: BioNeMo NIM embeddings are deployment-labelled
  (model key `bionemo-*`); they are never written into a local checkpoint's
  embedding space. Native adapters remain primary.

## Choosing for Enzyme-X workloads

1. **Default, reproducible, already-integrated**: ESM-2 650M
   (`protein_model_id`), or ProtT5/SaProt where their inductive biases fit
   the question (uniform tokenisation vs 3Di structure tokens).
2. **Newer/bigger representations, CPU–GPU flexible**: ESMC-300M (CPU OK) →
   600M → 6B (GPU, also powers ESMFold2). Verify licence at the pinned
   Biohub revision (MIT at time of writing).
3. **Remote/container deployments**: BioNeMo provider when a NIM is already
   deployed; otherwise local adapters avoid network/credential surface.
4. **Design hypotheses**: ESM3-open completions only — always hypotheses,
   never evidence. RFdiffusion/ProteinMPNN remain research tracks.

## What would change this document

A real benchmark: identical cluster splits, eligible experimental targets
(Sprint 1 gates), all candidate encoders run on the same proteins, metrics
with uncertainty. The harness exists (`scripts/multimodal_ablation.py`,
REPRESENTATION_BENCHMARKS.md); the data and GPU do not — yet. Until then,
no model is declared "best" for PETase activity prediction by Enzyme-X.
