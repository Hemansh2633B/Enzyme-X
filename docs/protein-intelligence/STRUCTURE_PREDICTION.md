# Structure Prediction

Enzyme-X registers every predicted structure distinctly
(`classification="predicted"`, engine-specific `source`, model version =
checkpoint id), plus a `ModelExecution` provenance row per run. Predicted
structures are never presented as experimental, and experimental
B-factors are never compared with predicted pLDDT.

## Engines

### OpenFold3 (default, pre-existing runner, improved)
`protein_intelligence/structure_prediction.predict_structure_openfold3`
drives `run_openfold predict` with an AF3-format query JSON. Sprint 2/3
additions: explicit `seeds` → `modelSeeds` (recorded in execution config),
and confidence sidecars harvested into `confidence_metadata`. The fake-
binary contract from Phase 7 is unchanged.

```bash
enzyme-x structures predict <id> --engine openfold3 --seeds 1,2
```

### ESMFold2 / ESMFold2-Fast (new)
In-process via `model_zoo/structure/esmfold2.ESMFold2Adapter` (Biohub
`esm` package). Verified upstream flow:
`EsmFold2Model.from_pretrained("biohub/ESMFold2.1", device=...)` +
`ESMFold2InputBuilder().fold(model, StructurePredictionInput(...),
num_loops=20, num_sampling_steps=100, seed=...)` →
`result.complex.to_mmcif()`, `result.plddt`, `result.ptm`, `result.iptm`.
Entities: protein chains (required), DNA/RNA, ligands by CCD or SMILES,
modified residues. `-Fast` is single-sequence only (an MSA request is a
`DataValidationError`, not a silent drop); the full variant accepts
`msa_path`. Both checkpoints embed an ESMC-6B trunk (~26 GB).

```bash
enzyme-x structures predict <id> --engine esmfold2-fast --seeds 1,2 --device cuda
enzyme-x structures predict <id> --engine esmfold2 --device cuda
```

### AlphaFold 3 official (external, operator-provisioned)
`model_zoo/structure/alphafold3.AlphaFold3Adapter` drives a user-supplied
official checkout's `run_alphafold.py` with documented JSON input
(`modelSeeds`, entity lists incl. `unpairedMsa`/`pairedMsa`/templates) and
parses documented outputs (`*_model.cif`, `*_ranking_scores.csv`,
`*_summary_confidences.json`). Parameters are request-gated under the
AlphaFold 3 Model Parameters Terms of Use — Enzyme-X never downloads,
bundles or redistributes them, and there is no code path that can.
OpenFold3 remains the open default.

```bash
export ENZYME_X_ALPHAFOLD3_PATH=/opt/alphafold3
export ENZYME_X_ALPHAFOLD3_MODEL_DIR=/opt/af3/params
export ENZYME_X_ALPHAFOLD3_DB_DIR=/opt/af3/db
enzyme-x structures predict <id> --engine alphafold3 --seeds 1
```

## Common contract

- Fixed argv subprocesses (no shell) for CLI engines; in-process calls for
  ESMFold2. Timeouts, non-zero exits and missing outputs fail the execution
  row honestly (status `failed`, error persisted) and raise — coordinates
  are never fabricated.
- **Structure cache keys** (`model_zoo/storage/cache.py`): sequence SHA-256
  + model id/revision + generation settings + MSA/template/input checksums
  + seeds. Re-running with a new checkpoint/settings creates a new artifact
  identity; old predictions are preserved.
- Confidence is stored verbatim per engine: pLDDT arrays summary + pTM/ipTM
  (ESMFold2), ranking_score/ipTM/pTM/fraction_disordered/has_clash (AF3),
  harvested JSON scalars (OpenFold3). Downstream feature engineering keeps
  these namespaces separate (see STRUCTURAL_FEATURES.md).
- After prediction: `structures analyze` (alignment/coverage) and
  `structures features` (descriptors) work uniformly across engines.

## Status

OpenFold3: integration-tested with fake binary (Phases 7 + Sprint 2/3).
ESMFold2/AF3: unit-tested against faithful fakes of the documented APIs;
real inference awaits `esm` package/GPU (ESMFold2) or an operator AF3
installation. Nothing here is scientifically benchmarked yet — protocol in
`docs/science/STRUCTURE_BENCHMARKS.md`.
