# Structure Model Comparison

All predictors below produce **computational predictions** registered with
`classification="predicted"` and a distinct `source` — never confused with
experimental structures (RCSB PDB) or database-predicted models (AlphaFold
DB). Confidence semantics differ per engine (pLDDT vs ranking score vs
aggregate score) and are stored in engine-specific namespaces; they are not
interchangeable and none of them is catalytic efficiency.

| Engine | Inputs | Outputs | MSAs/templates | Access in Enzyme-X | Licence (code / weights) |
|---|---|---|---|---|---|
| OpenFold3 | sequence (±MSA/ligands via AF3-format JSON) | mmCIF + confidence sidecars | Supported by runner config | Subprocess CLI (pre-existing default) | Apache-2.0 / Apache-2.0 |
| ESMFold2 (`biohub/ESMFold2`) | sequence(s), DNA/RNA, ligands (CCD/SMILES), modifications | all-atom mmCIF, pLDDT, pTM, ipTM | Optional MSA | In-process via Biohub `esm` pkg (gated) | MIT / MIT |
| ESMFold2-Fast (`biohub/ESMFold2-Fast`) | single sequence(s) (+ligands) | all-atom mmCIF, pLDDT, pTM, ipTM | Single-sequence only (no MSA reader) | In-process via `esm` pkg (gated); Enzyme-X default variant | MIT / MIT |
| AlphaFold 3 (official) | protein/DNA/RNA/ligand entities, MSAs, templates | mmCIF, ranking scores, confidences | Full (genetic DBs required) | Subprocess vs **operator** checkout (isolated env) | Apache-2.0 / **Model Parameters Terms of Use (request-gated)** |
| Boltz-2 | protein (+partner or ligand SMILES) | complex mmCIF, confidence, affinity head (log10 IC50 µM + probability) | Single-sequence or MSA server | Subprocess CLI (pre-existing, interaction family) | MIT / MIT |
| Chai-1 | FASTA: proteins, DNA/RNA, ligand SMILES | sampled complex CIFs (5 default) + aggregate scores | Optional MSA/template servers | Subprocess CLI via model-zoo adapter (gated) | Apache-2.0 / Apache-2.0 |

## Operational notes

- **ESMFold2 vs -Fast**: same trunk family; `-Fast` trades MSA conditioning
  for throughput (~26 GB checkpoint either way, ESMC-6B trunk embedded).
  v2.1 differs from v2 only in the confidence head (upstream statement) —
  coordinates are comparable, confidence calibration is not identical.
- **AlphaFold 3 is never the default**: OpenFold3 covers the open path.
  AF3 requires Linux, CC≥8.0 GPU, up to ~1 TB genetic databases and
  operator-held parameters; Enzyme-X cannot and does not fetch them.
- **Boltz-2 vs Chai-1** are interaction-hypothesis engines: Boltz adds an
  affinity head for soluble ligands; Chai-1 emphasises sampled complexes
  with aggregate scores and restraint support (Python API upstream; CLI
  here). Neither measures binding; neither evidences polymer degradation.
- **Determinism**: seeds are first-class (recorded in execution config and
  structure cache keys) for OpenFold3/ESMFold2/AF3/Boltz/Chai paths.
- **Selection honesty**: when an engine emits multiple samples, Enzyme-X
  registers the first/top-ranked candidate and records all candidate files
  in provenance — no silent re-ranking.

## Choosing

- Default structure prediction: OpenFold3 (open, integrated) or
  ESMFold2-Fast (single-sequence throughput, once provisioned).
- Hard targets/complexes where MSA matters: ESMFold2 (MSA) or OpenFold3;
  AF3 only with existing legitimate parameter access.
- Interaction hypotheses: Boltz-2 (affinity head) and/or Chai-1 (diverse
  samples); treat agreement between independent engines as stronger
  *computational* evidence than either alone — still not measurement.
- Experimental structures always outrank predictions for structural claims;
  predicted confidence never overrides missing experimental coverage.
