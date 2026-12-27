# Benchmark Report — Sprint 2/3 (sandbox measurements only)

What was actually measured, in the development sandbox (2 CPUs, 4 GiB RAM,
no GPU, no ML packages, Hugging Face unreachable), on 2026-12-27. Anything
requiring real weights/GPU/data is explicitly **not** claimed here; see
REPRESENTATION_BENCHMARKS.md / STRUCTURE_BENCHMARKS.md for protocols.

## Test-suite evidence (the primary quantitative record)

| Suite | Result |
|---|---|
| Unit tests (full) | **350 passed, 9 skipped** (torch/transformers/catboost/xgboost absent) |
| Integration tests (full) | **54 passed, 1 skipped** (network opt-in) |
| New Sprint 2/3 unit tests | 42 (registry/probes, ESMC/ESM3/ESMFold2 fakes, batch engine, BioNeMo transport, cache identity, Chai/AF3 adapters, tool parsers, ablation harness) |
| New Sprint 2/3 service tests | 14 (batched service embeddings, structural features, Chai/AF3/OpenFold3 runners, multimodal, CLI + API) |

These verify interfaces, honesty (gated failures), cache identity,
provenance persistence, and failure isolation — not predictive accuracy.

## Behavioural measurements (fakes, labelled synthetic)

- **ESMC adapter (fake Biohub module)**: padded batch of mixed-length
  sequences completes in exactly one forward call per bucket; layer
  selection returns the requested hidden state; a 40-residue sequence with
  16-residue windows produces chunked embeddings covering all residues
  (no truncation). Values are deterministic fills — plumbing evidence only.
- **Batch engine (counting fake adapter)**: failures inside a bucket fall
  back to per-item calls; a single bad record fails alone; input order is
  preserved across buckets. Service-level: identical sequences in one
  batch produce one creation + one same-batch reuse (no duplicate rows).
- **Structural features (synthetic 3-residue PDB)**: predicted structure
  yields `confidence_plddt_mean = 60.0` from CA B-factors (90/60/30) with
  correct pLDDT band fractions; the experimental twin yields B-factor-
  namespace descriptors only. Distinct per-structure schema versions;
  artifacts verified on disk. This validates computation plumbing on
  synthetic coordinates — it is not a structure-quality result.
- **Tool layers**: with DSSP/FreeSASA binaries absent, requested layers
  degrade to explicit warnings and absent descriptors (verified).

## Ablation harness on the real (empty) corpus

`scripts/multimodal_ablation.py` executed end-to-end: all three targets
`not_eligible` (Sprint 1 gates unmet, 0 eligible observations). No scores
exist; the report file records blockers per target. This is the honest
headline result for representation/feature benchmarking in this sprint.

## Explicitly not measured

- No GPU throughput/memory for any engine (no GPU).
- No ESMC/ESMFold2/ESM3/Chai-1/Boltz-2/AF3 real inference (packages/
  weights unavailable; HF unreachable in-sandbox).
- No encoder or structure-engine accuracy (no eligible data / no GPU).
- No BioNeMo endpoint behaviour beyond fake-transport contract tests.

Next measurement opportunity: a GPU host with the isolated environments
from MODEL_INSTALLATION.md. Record results against the protocols in
docs/science/, with checkpoint revisions and hardware in provenance —
only then do numbers enter BENCHMARK_REPORT successors.
