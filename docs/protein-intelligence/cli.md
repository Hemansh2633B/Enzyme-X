# Protein intelligence CLI

All commands accept a protein **internal id or UniProt accession** where a
protein argument is shown. Embedding/structure computations are lazy:
nothing downloads until a `generate`/`download`/`search` command runs.

## Proteins (extended)

```bash
enzyme-x proteins validate <id> [--no-save]   # sequence validation report table
enzyme-x proteins analyze <id>                # validation + 43 descriptors (persisted)
enzyme-x proteins profile <id> [--output f]   # consolidated JSON profile
```

## Features

```bash
enzyme-x features extract <id>                # descriptor table (category/value/unit)
```

## Embeddings

```bash
enzyme-x embeddings models                    # registry (no loading)
enzyme-x embeddings info                      # effective configuration (no loading)
enzyme-x embeddings generate <id> [<id>...] [--all] [--model-name esm2]
        [--model-id ...] [--revision ...] [--device cpu] [--dtype float32] [--force]
enzyme-x embeddings status [--protein <id>]   # executions + a protein's embeddings
```

`generate` is resumable and failure-isolated; output ends with
`execution <id>: status=… success=N failed=M/total`. Use
`--model-name fixture-test` for a fully offline run (test double — labelled
as such in every record).

## Structures

```bash
enzyme-x structures search <id> [--sources rcsb,alphafold]
        [--sequence-search] [--limit 5]
enzyme-x structures download <id> --source rcsb_pdb|alphafold_db \
        --external-id <ID> [--model-version v6]
enzyme-x structures analyze <id> --source ... --external-id ...
enzyme-x structures status [--protein <id>]
```

Experimental (RCSB) and predicted (AlphaFold) results are listed in
separate columns/rows by classification; confidence kind (`bfactor` vs
`plddt`) is always printed with its namespace note.

## Intelligence

```bash
enzyme-x intelligence report <id> [--output profile.json]
enzyme-x intelligence export <id> --format json|csv|npy --output <path|dir>
```

## Doctor

```bash
enzyme-x doctor --check-protein-models
```

Reports torch/transformers/Bio/numpy presence, configured model +
revision pinning, and derived-directory readiness. **Never downloads** —
safe for CI/support bundles.


## Sprint 2/3 commands

Foundation-model and structural-tooling commands added in Sprint 2/3
(all probes are download-free; unknown keys/engines fail with exit code 1
and actionable messages):

```bash
# Model registry (typed cards, licences, readiness)
enzyme-x models list
enzyme-x models show esmc-300m
enzyme-x models probe esmc-300m        # JSON; ready/configured/dependencies
enzyme-x models probe                  # all models
enzyme-x models install-info esmfold2-fast

# Structure prediction (multi-engine; seeds recorded in provenance)
enzyme-x structures predict <id> --engine openfold3 --seeds 1,2
enzyme-x structures predict <id> --engine esmfold2-fast --seeds 1 --device cuda
enzyme-x structures predict <id> --engine esmfold2 --device cuda
enzyme-x structures predict <id> --engine alphafold3 --seeds 1

# Structural features + search
enzyme-x structures features <id> --source rcsb_pdb --external-id 1ABC \
    --model-version <ver> --dssp --freesasa
enzyme-x structures foldseek <structure-pdb-path> --db <db-dir>

# Interactions (hypotheses; Boltz-2 default, Chai-1 gated)
enzyme-x interactions predict <id> --smiles CCO --engine boltz2
enzyme-x interactions predict <id> --smiles CCO --engine chai1
enzyme-x interactions predict <id> --partner-protein <id2> --engine chai1

# Multimodal profile
enzyme-x intelligence multimodal <id> [--output profile.json]
```

## Sprint 2/3 API endpoints

```
GET  /api/v1/models/{model_key}              # typed card + probe (404 if unknown)
GET  /api/v1/tools/status                    # binary/tool availability map
GET  /api/v1/proteins/{id}/multimodal        # grouped multimodal profile
POST /api/v1/proteins/{id}/structures/features   # structural feature extraction
```

## Sprint 4+5 commands

```bash
enzyme-x hpc hardware [--json]
enzyme-x hpc doctor
enzyme-x hpc resources --workload embedding --items 1000
enzyme-x hpc jobs list|inspect <id>|cancel <id>
enzyme-x hpc benchmark [--quick]
enzyme-x hpc workflow run demo|research|<spec.json>
enzyme-x hpc workflow status <workflow_id>
enzyme-x prediction optimize --target tpa_release --model ridge --trials 24
enzyme-x prediction compare <run_a> <run_b>
enzyme-x prediction leakage-audit --target tpa_release [--strategy chronological]
enzyme-x prediction uncertainty-audit <run_id>
enzyme-x prediction benchmark --target tpa_release
enzyme-x prediction ablation --target tpa_release
enzyme-x experiments list|show <run_id>|compare <a> <b>|replay <run_id>
```

## Sprint 6 commands

```bash
enzyme-x active-learning benchmark --target tpa_release --seeds 42,43,44
enzyme-x active-learning compare <run_a> <run_b>
enzyme-x active-learning explain <run_id> [protein_id]
enzyme-x research loop create "<objective>" --max-tasks 20
enzyme-x research loop run|pause|resume|status <session_id>
enzyme-x research loop compare <iter_a> <iter_b>
enzyme-x research loop report <session_id> --output-dir reports/
enzyme-x research gaps [--session ID] [--status S]
enzyme-x research iterations <session_id>
```
