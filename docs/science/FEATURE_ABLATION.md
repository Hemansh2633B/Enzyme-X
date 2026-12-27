# Feature Ablation (Phase J)

## Harness

`scripts/multimodal_ablation.py` (see REPRESENTATION_BENCHMARKS.md for the
full protocol). For each target: versioned dataset via the existing
builder → `assemble_matrix` blocks (conditions / descriptors / embeddings /
structural) → each numeric block alone + manifest-fused combination,
evaluated under **identical** sequence-cluster GroupKFold splits
(dummy / Ridge / RandomForest). Categorical condition columns are excluded
from this numeric ablation (documented scope limit; the Sprint 1 baseline
script covers the full mixed-type matrix).

## What it reports when things are missing (the current reality)

Run 2026-12-27 against this deployment's database (no PAZy corpus loaded):

| Target | Status | Reason |
|---|---|---|
| `pet_mass_loss` | `not_eligible` | Sprint 1 gates unmet (0 eligible observations) |
| `tpa_release` | `not_eligible` | Sprint 1 gates unmet |
| `mhet_release` | `not_eligible` | Sprint 1 gates unmet (oligomer target also has zero eligible rows) |

No metrics exist, and none are presented. The harness's unit tests verify
the machinery on synthetic arrays (labelled plumbing checks, never
evidence): identical splits across groups, fusion manifest correctness,
and the insufficient-data path.

When embeddings/structural features are absent for a *ready* dataset, the
report names the missing block and why (`unavailable_blocks`) instead of
zero-filling — an absent block is a finding about the pipeline, not a
score of zero.

## How to read future ablation output

- Compare blocks only within the same target + split protocol + dataset
  version (dataset id/checksum are in the report).
- A fused block beating its parts must ship with the fusion manifest;
  inspect per-block contributions before claiming synergy.
- `evidence_class: synthetic` reports (if ever produced on seeded test
  data) validate plumbing only and must never be quoted as performance.
- If embedding blocks come from different checkpoints across rows, the
  dataset builder's single-model selection governs — mixed spaces are
  rejected upstream by cache identity, and this harness does not re-mix.
