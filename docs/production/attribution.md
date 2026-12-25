# Third-Party Attribution Registry

Licence audit (Phase 7, §19). Enzyme-X itself is MIT (`LICENSE`).
Components below keep their own licences; this registry records what ships,
what is fetched at runtime, and what must never be redistributed by Enzyme-X.

## Bundled/runtime Python dependencies (see SBOM per release)

Generated per release by `scripts/generate_sbom.py` (CycloneDX) with
licence names from package metadata. Highlights: FastAPI/Starlette (BSD-3),
SQLAlchemy (MIT), Alembic (MIT), pydantic (MIT), httpx (BSD-3),
pandas/numpy/scipy (BSD), scikit-learn (BSD-3), Biopython (Biopython
licence), CatBoost/XGBoost (Apache-2.0, optional `modeling` extra),
PyTorch/transformers (BSD/Apache-2.0, optional `protein` extra),
psycopg (LGPL-3.0, optional `postgres` extra). Frontend: React (MIT),
TypeScript/Vite (MIT), Cytoscape.js (MIT).

## External scientific models (fetched at runtime, never bundled)

| Component | Provider | Licence / terms | Handling |
|---|---|---|---|
| ESM-2 `facebook/esm2_t33_650M_UR50D` | Meta AI (Hugging Face) | Model licence on HF hub (research use per model card) | Downloaded lazily to user cache only; never committed or shipped in wheels/images |
| Other HF protein models | respective authors | per-model card | same; pin revision via `ENZYME_X_PROTEIN_MODEL_REVISION` |
| ProtT5-XL-UniRef50 (`Rostlab/prot_t5_xl_uniref50`) | Rostlab / ProtTrans | Apache-2.0 | lazy-loaded via `protein` extra; never bundled |
| SaProt-650M-AF2 / 35M-AF2 (`westlake-repl/*`) | Su et al., ICLR 2024 | MIT (see upstream card) | lazy-loaded; `trust_remote_code` off by default |
| OpenFold3 (PyPI `openfold3`) | OpenFold consortium / AlQuraishi Lab | Apache-2.0 | optional `openfold3` extra; external binary, weights via `setup_openfold` |
| Boltz-2 (PyPI `boltz`) | Passaro et al. 2025 | MIT (code + weights) | optional `boltz` extra; external binary, weights fetched by the tool |

## External scientific data (fetched at runtime, never bundled)

| Source | Terms | Handling |
|---|---|---|
| PAZy (plastic degradation database) | academic use; cite PAZy | imported into user's DB with provenance; not redistributed by Enzyme-X |
| UniProt | CC BY 4.0 | store accession/provenance per record |
| Europe PMC | free-to-read articles; abstracts per publisher terms | store metadata + evidence refs, respect source licences |
| RCSB PDB / AlphaFold DB | PDB data CC0/public; AlphaFold models per EBI terms | metadata + structure files in user storage only |

## Rule

Installation artifacts (wheel/sdist/Docker images) contain **no** third-party
model weights and **no** scientific datasets. Anything fetched at runtime
stays in the operator's data directory under the provider's terms.
