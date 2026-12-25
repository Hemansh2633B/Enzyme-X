# Advanced Protein Models: ProtT5, SaProt, OpenFold3, Boltz-2

In addition to the default ESM-2 embeddings (Phase 2), Enzyme-X ships
pluggable backends for alternative sequence embeddings, structure-aware
embeddings, structure prediction, and protein–molecule interaction
hypotheses. Everything is lazy-loaded, cached under your data dir, and
fails honestly when a dependency or executable is unavailable — nothing
here fabricates outputs, and all results are computational predictions,
never experimental evidence.

## Embedding backends (registry)

Backends are selected by model name (`--model-name` on
`enzyme-x embeddings generate`, or `ENZYME_X_PROTEIN_MODEL_ID`). Each
model is its own embedding space — cache keys include the exact model +
revision, and vectors from different models are never mixed.

| Model name | Model | Dim | Notes |
|---|---|---|---|
| `esm2` (default) | facebook/esm2_t33_650M_UR50D (+ 8M…3B variants) | 1280 | Phase 2 flagship |
| `prot_t5` | Rostlab/prot_t5_xl_uniref50 | 1024 | T5 encoder; U/Z/O/B→X, space-joined residues; 3B params — CPU-heavy |
| `saprot` | westlake-repl/SaProt-650M-AF2 | 1280 | Structure-aware; requires 3Di tokens (below) |
| `saprot-35m` | westlake-repl/SaProt-35M-AF2 | 480 | Smaller SaProt |

```bash
enzyme-x embeddings models                       # list registry
enzyme-x embeddings generate <id> --model-name prot_t5
enzyme-x embeddings generate <id> --model-name saprot --saprot-tokens-file tokens.tsv
```

Requirements: the `protein` extra (torch + transformers). Weights are
downloaded lazily on first use into `derived/models` — never bundled.

### SaProt structure tokens

SaProt consumes the sequence plus one Foldseek 3Di token per residue.
Tokens are supplied as a TSV keyed by UniProt accession:

```
accession<TAB>3Di-token-string
P12345      qqell...
```

- Set via `--saprot-tokens-file path.tsv` or `ENZYME_X_SAPROT_TOKENS_FILE`.
- Produce tokens by running Foldseek over structure files (PDB/mmCIF
  from RCSB/AlphaFold/OpenFold3) with your Foldseek installation; the
  token string must align 1:1 with the stored protein sequence.
  Enzyme-X validates this and **refuses sequence-only SaProt embedding**
  (no silent fallback to a different representation).
- The tokens digest is part of the embedding cache identity: different
  tokens for the same sequence produce a distinct cached embedding.
- Some upstream checkpoints ship custom modeling code. Loading uses
  `trust_remote_code=False` by default; set
  `ENZYME_X_SAPROT_TRUST_REMOTE_CODE=1` only for checkpoints you trust.

## Structure prediction — OpenFold3

OpenFold3 (Apache-2.0) is an open reproduction of AlphaFold3. Enzyme-X
invokes it as an external binary with an AlphaFold3-format JSON query:

```bash
pip install openfold3 && setup_openfold        # or: uv sync --extra openfold3
enzyme-x structures predict <protein-id-or-accession>
```

- Executable resolution: `--engine openfold3` (only engine), then
  `ENZYME_X_OPENFOLD3_PATH`, then `run_openfold`/`openfold3` on PATH.
- The predicted mmCIF is stored in the structure cache and registered
  as a `ProteinStructure` with `source=openfold3`,
  `classification=predicted` — kept strictly separate from experimental
  and AlphaFold-DB structures, with a `ModelExecution` provenance record.
- Runs are subprocess calls with fixed argv and a configurable timeout
  (`ENZYME_X_STRUCTURE_TOOL_TIMEOUT_SECONDS`, default 3600 s). MSA
  generation follows upstream OpenFold3 behaviour (ColabFold server or
  local tools, per its own configuration).
- Missing binary → clear error with install instructions; nothing is
  registered.

## Interaction hypotheses — Boltz-2

Boltz-2 (MIT) jointly predicts complex structures and binding
affinities. Enzyme-X builds the Boltz YAML input and runs
`boltz predict`:

```bash
pip install boltz                               # or: uv sync --extra boltz
# protein–ligand hypothesis (ligand given as SMILES):
enzyme-x interactions predict <protein> --smiles "CCO"
# protein–protein hypothesis:
enzyme-x interactions predict <protein> --partner-protein <partner>
```

- By default MSAs are **not** built (`msa: empty`, single-sequence
  mode); pass `--use-msa-server` (or `ENZYME_X_BOLTZ_PATH` environments
  with `ENZYME_X_BOLTZ_USE_MSA_SERVER=true`) to use the Boltz MSA
  server, which needs network access.
- Outputs: the predicted complex (registered like OpenFold3 results,
  `source=boltz2`), plus parsed `confidence_score`/`ptm`/`iptm` and —
  for ligand runs — affinity outputs (`affinity_pred_value` =
  predicted log10 IC50 in µM, `affinity_probability_binary` = binder
  probability). All are recorded on the `ModelExecution` and labelled
  computational hypotheses in CLI/API output.
- Affinity values are model predictions for prioritisation only; they
  are never treated as measurements, and never enter training data.

## Regression suite (existing, Phase 3)

Quantitative endpoint regression already ships with Ridge, Random
Forest, ExtraTrees, HistGradientBoosting, and — via the `modeling`
extra — CatBoost and XGBoost, under leakage-safe splits with conformal
uncertainty. See `docs/prediction/`.

## Licensing summary

ESM-2 MIT · ProtT5 Apache-2.0 · SaProt MIT · OpenFold3 Apache-2.0 ·
Boltz-2 MIT (code + weights). Weights are fetched at runtime into your
cache under upstream terms; Enzyme-X redistributes none of them. See
`docs/production/attribution.md`.
