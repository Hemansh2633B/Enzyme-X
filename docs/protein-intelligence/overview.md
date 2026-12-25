# Protein intelligence — overview (Phase 2)

Phase 2 extends the Phase 1 research database with a **reproducible protein
intelligence layer**: sequence validation, physicochemical descriptors,
ESM-2 protein-language-model embeddings, experimental (RCSB PDB) and
predicted (AlphaFold DB) structure retrieval and analysis, and consolidated,
labelled feature profiles for downstream (future) modelling.

## Design principles

- **CPU-first.** Everything works without a GPU. GPU is optional and never
  required. The default embedding checkpoint is the flagship ESM-2 650M
  model (`facebook/esm2_t33_650M_UR50D`, 33 layers, 1280-dim); smaller
  checkpoints (8M/35M/150M) and the 3B model are selectable via the model
  registry or `ENZYME_X_PROTEIN_MODEL_ID` (see `esm2-integration.md` for
  sizing guidance).
- **Heavy dependencies are optional.** `torch`/`transformers` live in the
  `protein` extra, Biopython in the `structure` extra. A plain
  `uv sync --extra dev` install never downloads a model and never needs torch.
- **No weights in git.** Model weights live only in the local cache
  (`data/derived/models`); embedding/structure artifacts in
  `data/derived/{embeddings,structures,feature_sets}`. All are gitignored.
- **Lazy loading.** Constructing an adapter loads nothing. Weights download
  only on the first explicit `load()`/generation call.
- **Content-addressed artifacts.** Every embedding is keyed by
  (sequence SHA-256 + model/tokenizer revision + layer + pooling +
  windowing + dtype). Re-running reuses the cache; changing any component
  creates a new, separately-addressed entry. Nothing is silently overwritten.
- **Originals are never modified.** Phase 1 stored sequences are read-only
  inputs. Validation, windowing, and chunking happen in analysis space and
  are fully recorded; residue deletions/replacements never happen silently.
- **Experimental ≠ predicted.** RCSB PDB experimental structures and
  AlphaFold DB predictions are stored, analysed, and exported in strictly
  separate namespaces. AlphaFold pLDDT is model confidence; it is never
  reported as an experimental B-factor, resolution, or activity.
- **Provenance everywhere.** Every descriptor/embedding carries its method,
  software versions, sequence checksum, and timestamp.

## What Phase 2 deliberately does *not* do

- No activity/stability regression training (that is Phase 3).
- No structure prediction (no ESMFold/AlphaFold inference) — only retrieval
  of existing experimental structures and AlphaFold DB predictions.
- No other protein language models are implemented (the registry defines the
  namespace; only ESM-2 and an offline test fixture exist).
- No fine-tuning.

## Architecture

```
Phase 1 sources ──► proteins (PostgreSQL/SQLite, Phase 1 tables)
                        │
                        ▼
protein_intelligence/
  sequence/     validation, SHA-256, FASTA (read/write)
  features/     descriptor registry + Biopython physicochemical features
  embeddings/   config, windowing, store, fixture, ESM-2 adapter, registry
  structures/   RCSB + AlphaFold adapters, store, structural analysis
  consolidation/ profile assembly + labelled exports (JSON/CSV/NPY)
  service.py    DB + artifact orchestration (ProteinIntelligenceService)
                        │
database/protein_models.py   Phase 2 tables (same Base/session/migrations)
api/routes.py                /proteins/{id}/… , /models, /model-executions
cli/main.py                  proteins validate/analyze/profile, features,
                             embeddings, structures, intelligence groups
```

Phase 1 models, migrations, and services are untouched; Phase 2 adds new
tables via migration `b9311f03f31b` and reads Phase 1 protein records.

## Quick start

```bash
uv sync --extra dev --extra protein --extra structure   # full Phase 2
enzyme-x init

# validate + descriptors
enzyme-x proteins validate A0A0K8P6T7
enzyme-x proteins analyze A0A0K8P6T7

# embeddings (first run downloads the 650M checkpoint once, ~2.6 GB fp32)
enzyme-x embeddings info
enzyme-x embeddings generate A0A0K8P6T7

# structures (experimental vs predicted are listed separately)
enzyme-x structures search A0A0K8P6T7
enzyme-x structures download A0A0K8P6T7 --source rcsb_pdb --external-id 5XJH
enzyme-x structures analyze A0A0K8P6T7 --source rcsb_pdb --external-id 5XJH

# consolidated profile
enzyme-x intelligence report A0A0K8P6T7 --output profile.json
enzyme-x intelligence export A0A0K8P6T7 --format npy --output ./bundle
```

See the sibling documents in this directory for details.
