# Design & Molecular-Dynamics Feasibility (Phase 8 — evaluated, gated)

This document completes the **investigation** mandated for RFdiffusion,
RFD4-Proteina, ProteinMPNN, LigandMPNN, ESM3-generation and molecular
dynamics. Conclusion: all remain **isolated optional research tracks**;
none is integrated, and none belongs in the default PETase discovery
pipeline. Outputs of any future enablement would be COMPUTATIONAL /
HYPOTHESIS class, would require expert review, and would never be
presented as synthesis-ready constructs or wet-lab protocols.

| Tool | Role if ever enabled | Prerequisites missing today | Exit criteria to revisit |
|---|---|---|---|
| RFdiffusion | Backbone hypothesis exploration around known folds | RosettaMPNN stack, GPU, licence pinning | A defined structural question that cheaper methods (retrieval + prediction) cannot answer |
| RFD4-Proteina | Generative modelling research | Same as above + checkpoint availability/licence verification | Published PET-relevant validation of the track |
| ProteinMPNN | Sequence scoring / computational comparison of natural sequences | Weights + fixed-backbone inputs; scoring calibration | Demonstrated added signal over PLM embeddings on stored data |
| LigandMPNN | Ligand-context sequence scoring | Chemically justified ligand context; PET polymer surface is **not** a ligand | A soluble-analogue study question explicitly scoped as such |
| ESM3 (generation) | Sequence/structure/function-conditioned hypotheses | `esm` package, weights, **licence conflict unresolved** (register) | Licence resolved at pinned revision + API smoke run |
| MD (GROMACS/OpenMM) | Stability/conformational hypotheses for selected structures | **PET-oligomer force-field parametrisation (open problem in-project)**, topology build, equilibration + replicate protocol, HPC budget | Validated substrate model + literature protocol + independent replicates; results must add information beyond static prediction |

## Molecular dynamics — specific blockers (detail)

1. **Substrate model**: PET as a polymer surface has no validated
   small-molecule parameter set in this project; oligomer analogues
   (BHET/MHET/TPA) would need GAFF/CGenFF-class parametrisation with
   charge validation — not yet justified by any stored experimental
   binding data.
2. **Force-field coverage**: protein (Amber/ff14SB-class) + ligand
   compatibility, PET partial charges, and water model must be chosen
   and frozen before any trajectory means anything.
3. **Stability vs function**: RMSD/RMSF stability, contact persistence
   and conformational drift are structural hypotheses; they are not
   binding affinity, not catalysis, and not degradation.
4. **Runtime/replication**: meaningful MD needs multi-replicate,
   HPC-scale sampling whose value over Boltz-2/OpenFold3 confidence is
   currently unproven for this question.

Decision recorded: **do not build** until blockers 1–2 have a reviewed,
literature-backed solution. Availability probing is already in place
(`probe_model("molecular-dynamics")` → `gmx` executable check;
`hpc.hardware` tool discovery).

## Governance for any future design track

- Separate namespace, separate evidence class, opt-in CLI only.
- Every generated artifact carries model/version/seed/prompt-provenance.
- No synthesis instructions, no construct sequences presented for
  production, no claim of PET degradation — ever.
