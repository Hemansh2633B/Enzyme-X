# Structural Analysis

## Existing infrastructure (preserved)

- Experimental structures via RCSB; computed structures via AlphaFold DB —
  kept in separate provenance categories with coverage/confidence metadata.
- OpenFold3 runner (subprocess, honest failure without the binary) and
  Boltz-2 interaction runner (affinity/confidence parsed as COMPUTATIONAL
  hypotheses, never measured binding).
- Structural descriptors (coverage/confidence family) feed feature group D.

## Phase 4 additions / evaluations

- **ESMFold2/2.1(-Fast)**: carded as the fast-structure candidate
  (Biohub, MIT per card research — re-verify at pinned revision). No runner
  shipped: it needs the `esm` package + GPU and a smoke run first; adding
  it later follows the OpenFold3 subprocess pattern. Hierarchy enforced by
  policy: existing experimental → existing computed → fast prediction →
  selective high-compute prediction. Never blindly re-predict what is known.
- **AlphaFold 3 official**: deliberately not integrated (weight terms;
  see licensing register). OpenFold3 covers the open path.
- **Foldseek / MMseqs2 / DSSP / FreeSASA / HMMER**: probed by hardware
  discovery; binaries absent in this environment, so no new descriptors
  are claimed. Fold/similarity never implies substrate specificity or
  catalytic equivalence.
- Confidence measures (pLDDT/PAE/pTM/ipTM where produced) are stored as
  *structure-confidence* fields, never as catalytic-function evidence.

## Interaction analysis boundary

PET is a polymer; a soluble oligomer or small-molecule analogue in a
Boltz-2/OpenFold3 complex prediction is not a PET surface. Every
interaction record carries model/version, input identity, confidence and
affinity outputs (where supported), assumptions and limitations, and is
kept apart from measured binding/activity.

## Optional tracks: design + molecular dynamics (Phase 8 — evaluated, not built)

- RFdiffusion, RFD4-Proteina, ProteinMPNN, LigandMPNN, ESM3-generation:
  registered as isolated research tracks only. They are not part of the
  PETase discovery pipeline, generate no wet-lab/synthesis guidance, and
  any future output would be labelled COMPUTATIONAL hypothesis requiring
  expert review. No placeholder integrations were shipped.
- Molecular dynamics (GROMACS/OpenMM): **feasibility-gated**. Blockers:
  no validated PET-oligomer force-field parametrisation in-project, no
  justified substrate model, no replicate/stability protocol. MD would
  only be introduced if it adds information beyond existing predictions;
  stability/binding/conformational signals would remain distinct evidence
  classes from degradation. Until then: not run.
