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
