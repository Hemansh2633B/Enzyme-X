# Model Installation Guide

Enzyme-X core dependencies never include heavyweight ML stacks. Every
foundation/structure model is an **optional, isolated-environment**
installation. Nothing here downloads weights automatically: the first
explicit inference call loads checkpoints through the upstream library
(`from_pretrained`), which is the operator's deliberate action.

Verify any installation with the download-free probe:

```bash
enzyme-x models probe            # table of all readiness flags
enzyme-x models probe esmc-300m  # one model, JSON
enzyme-x models install-info esmfold2-fast
```

## Optional dependency groups (pyproject)

| Extra | Provides | Notes |
|---|---|---|
| `protein` | torch + transformers + safetensors | ESM-2 / ProtT5 / SaProt local adapters |
| `esm` | Biohub `esm>=3` (pulls its own torch) | ESMC, ESMFold2/-Fast, ESM3-open. **Not** in `all`/`full` — install isolated |
| `chai` | `chai_lab==0.6.1` | Chai-1 CLI. Linux + CUDA/bf16 GPU |
| `boltz` | `boltz>=2.2,<3.0` | Boltz-2 CLI (pre-existing) |
| `openfold3` | `openfold3>=0.5,<1.0` | OpenFold3 CLI (pre-existing) |
| `structure` | biopython | Structure parsing/analysis (core-adjacent) |
| `all` / `full` | CPU-friendly modelling set | Intentionally excludes esm/chai/boltz/openfold3 |

Recommended pattern — one venv per heavy stack, shared Enzyme-X core:

```bash
python -m venv .venv-core && .venv-core/bin/pip install -e '.[all]'
python -m venv .venv-esm  && .venv-esm/bin/pip  install -e '.[esm]'   # ESMC/ESMFold2/ESM3
python -m venv .venv-chai && .venv-chai/bin/pip install -e '.[chai]'  # Chai-1
```

Point Enzyme-X at the stack either by running its CLI from that venv, or
via executables (`ENZYME_X_CHAI_LAB_PATH`, `ENZYME_X_BOLTZ_PATH`,
`ENZYME_X_OPENFOLD3_PATH`).

## Per-model recipes

### ESMC (300M / 600M / 6B)
```bash
pip install 'esm>=3'
ENZYME_X_ESMC_MODEL_ID=biohub/ESMC-300M   # or 600M / 6B
enzyme-x embeddings generate <id> --model-name esmc-300m --device cpu   # 300M CPU OK
enzyme-x models probe esmc-300m
```
Pin revisions for reproducibility (`--revision <commit>`); the resolved
revision is recorded in every embedding's provenance/cache key. 6B ≈ 25 GB
weights — GPU strongly recommended. Local-files-only mode:
`ENZYME_X_PROTEIN_LOCAL_FILES_ONLY=true`.

### ESM3-open (generative hypotheses)
```bash
pip install 'esm>=3'   # same env as ESMC
```
Only `esm3-open` (MIT) is wired. Hosted ESM3 variants require a Biohub API
key under non-commercial terms and are intentionally unsupported.

### ESMFold2 / ESMFold2-Fast
```bash
pip install 'esm>=3'   # CUDA GPU recommended; CPU works for short chains (~25 GB RAM)
enzyme-x structures predict <id> --engine esmfold2-fast --seeds 1,2
enzyme-x structures predict <id> --engine esmfold2 --device cuda   # MSA-capable variant
```
Checkpoint ~26 GB downloads on first load. `--model-id biohub/ESMFold2.1`
pins the 2.1 confidence-head refresh.

### AlphaFold 3 (official, operator-provisioned only)
Never bundled. Requirements (upstream): Linux, NVIDIA GPU CC≥8.0,
≥64 GB RAM, up to ~1 TB genetic databases, model parameters obtained under
the **AlphaFold 3 Model Parameters Terms of Use**.
```bash
git clone https://github.com/google-deepmind/alphafold3   # Apache-2.0 code
# Request parameters via upstream form; provision DBs; build its container/env.
export ENZYME_X_ALPHAFOLD3_PATH=/opt/alphafold3
export ENZYME_X_ALPHAFOLD3_MODEL_DIR=/opt/af3/params
export ENZYME_X_ALPHAFOLD3_DB_DIR=/opt/af3/db
enzyme-x structures predict <id> --engine alphafold3 --seeds 1
```
Enzyme-X has no code path that downloads AF3 parameters.

### OpenFold3 / Boltz-2 (pre-existing subprocess engines)
```bash
pip install openfold3 && setup_openfold        # or set ENZYME_X_OPENFOLD3_PATH
pip install boltz                               # or set ENZYME_X_BOLTZ_PATH
enzyme-x structures predict <id> --engine openfold3 --seeds 1,2
enzyme-x interactions predict <id> --smiles CCO --engine boltz2
```

### Chai-1
```bash
pip install chai_lab==0.6.1        # Linux + CUDA/bf16 GPU; weights auto-download on first run
# Optional: export CHAI_DOWNLOADS_DIR=/path/to/weights
enzyme-x interactions predict <id> --smiles CCO --engine chai1
enzyme-x interactions predict <id> --partner-protein <id2> --engine chai1
```

### BioNeMo NIM provider (no local install)
Deploy a BioNeMo NIM container (or use a hosted BioNeMo endpoint), then:
```bash
export ENZYME_X_BIONEMO_ENDPOINT=http://localhost:8000   # your deployment; nothing bundled
export ENZYME_X_BIONEMO_API_KEY_ENV=NGC_API_KEY          # name of the var holding your key
export NGC_API_KEY=...                                    # in your secret manager, never in git
enzyme-x embeddings generate <id> --model-name bionemo-esm2
enzyme-x models probe bionemo-esm2
```
Endpoint path defaults (`/esm2/embeddings`) are deployment-configurable in
code (`BioNeMoProvider(endpoint_path=...)`); confirm against your NIM's
OpenAPI document.

### External tools (Foldseek / DSSP / FreeSASA / HMMER / InterProScan / MMseqs2)
Install binaries per upstream instructions; point Enzyme-X at them:
```bash
export ENZYME_X_FOLDSEEK_PATH=/opt/bin/foldseek
export ENZYME_X_DSSP_PATH=/opt/bin/mkdssp
export ENZYME_X_FREESASA_PATH=/opt/bin/freesasa
export ENZYME_X_HMMSEARCH_PATH=/opt/bin/hmmscan
export ENZYME_X_INTERPROSCAN_PATH=/opt/interproscan/interproscan.sh
enzyme-x models probe foldseek   # or GET /api/v1/tools/status
```
Pfam annotation also needs a Pfam-A HMM database file
(`hmmpress` it first); InterProScan needs its Java + bundled/member DBs.

## Verification checklist (per model, after install)

1. `enzyme-x models probe <key>` → `ready: true`.
2. Smoke-run on one short sequence/protein; confirm an execution row with
   model id + revision + software versions was persisted.
3. Re-run: second run must hit the content-addressed cache (embeddings) or
   reproduce under the same seed (structures) — never silently mix revisions.
4. Record checkpoint revision + this guide's date in your lab protocol.
