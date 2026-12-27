# Enzyme-X — Initial Repository Audit (Phase 0)

- **Branch / base:** `arena/0f21706d-enzyme-x` from `fff86e5fef07dc66e772cbea55a06412208c6731` (main)
- **Date:** 2026-12-27
- **Method:** direct source inspection of every package, test execution, and comparison of
  the PAZy parser against the official PAZy v4.2 populated example and empty template
  (`https://www.pazy.eu/downloads/pazy_polymer_assay_example_v4_2.json`,
  `.../pazy_polymer_assay_empty_template_v4_2.json`, retrieved 2026-12-27).
  Sandbox outbound network is restricted to an allowlist that does **not** include
  `pazy.eu`; the two official JSON documents were retrieved through the platform web
  fetcher and are vendored verbatim into `tests/fixtures/` for regression testing.
- **Rule applied:** a capability is classified *verified* only where tests were executed
  in this audit, not merely because documentation exists.

## Classification legend

| Code | Meaning |
|---|---|
| V | Implemented and verified (tests executed) |
| W | Implemented but requiring validation |
| P | Partially implemented |
| M | Missing |
| R | Research-only prototype |
| X | Not appropriate for this project (in current form) |

## Repository shape

149 Python source files under `src/enzyme_x/`, 181 including tests. Existing layout is a
mature platform (FastAPI + SQLAlchemy + Typer CLI + React/Vite frontend), **not** a stub.
Top-level packages: `core`, `sources` (PAZy/UniProt/Europe PMC clients), `datasets`,
`services` (ingestion), `database` (models + Alembic migrations), `protein_intelligence`
(embeddings, structures, features, interactions), `prediction`, `active_learning`,
`knowledge_graph`, `evidence_integration`, `research`, `reproducibility`, `api`, `cli`.

## Component audit

| Component | Class | Evidence / notes |
|---|---|---|
| Core schemas (`core/schemas.py`, `core/enums.py`) | V | `ExperimentRecord` preserves original value/unit, `normalized_*` NULL by design, material categories polymer/oligomer/monomer/model_substrate/unknown, evidence types separated. Missing structured fields for measurement qualifier/uncertainty/replicates/digitisation (Phase 1 fixes additively). |
| Database models + migrations | W | `experiments` table mirrors `ExperimentRecord`; Alembic versions exist. New Phase 1 columns require an additive migration (done in Phase 1). `create_all` fallback used in tests. |
| PAZy REST protein client (`sources/pazy`) | W | Parses protein pages; accession/name matching is conservative. Not re-validated live in this sandbox (network allowlist). |
| UniProt client | W | Accession-only enrichment; sequence conflicts recorded, never overwritten. |
| Europe PMC client | W | Metadata + open-access only; abstracts treated as literature assertions. |
| **PAZy assay importer (`datasets/importers/pazy_assays.py`)** | **P — defective vs official v4.2** | See critical findings below. Legacy/simplified fixture parses; official populated example yields **zero** experiments. |
| Dataset validation (`datasets/validation.py`) | V | Reports problems; never invents data. |
| Ingestion service (`services/ingestion.py`) | V | `upsert_experiment` refuses name-only protein fabrication (requires PAZy id or accession), dedupes by `(source, source_record_id)`. |
| Sequence validation / descriptors | V | Normalization, MD5, length, invalid-residue handling. |
| ESM-2 adapter (`embeddings/esm2.py`) | W | Genuine batched padded inference, length bucketing, windowed long sequences, OOM fallback. Unit tests skip without torch/transformers in this sandbox (9 skips observed); logic verified by code inspection + mock-based tests elsewhere. |
| ProtT5 adapter | W | Same pattern; CPU-heavy 3B encoder. Not run here (no torch). |
| SaProt adapter | W | Requires Foldseek 3Di tokens; refuses sequence-only embedding. No token file in sandbox. |
| Fixture embedding model | V | Deterministic offline test double, explicitly labelled non-scientific. Used for CI/demo paths. |
| Embedding store | V | Atomic writes, checksums, content-addressed layout `<model>/<revision>/<seq_sha256>/`. |
| Embedding service batch (`generate_embeddings_batch`) | P | Resumable and failure-isolated, but loops **per protein** calling `embed_sequence`; does not exploit adapters' `embed_batch`. Phase 7 adds length-bucketed batched worker path. |
| Structures: RCSB adapter | W | Experimental structure retrieval. |
| Structures: AlphaFold DB adapter | W | Computed-structure retrieval; provenance kept separate from experimental. |
| Structure prediction: OpenFold3 (`structure_prediction.py`) | W | Honest subprocess runner; fails with install instructions when binary absent. No `run_openfold` in sandbox. |
| Interactions: Boltz-2 (`interactions.py`) | W | Fixed-argv runner, affinity parsing; predictions labelled computational. No `boltz` binary in sandbox. |
| Structural descriptors / analysis | P | Coverage/confidence descriptors exist; DSSP/FreeSASA/Foldseek/MMseqs2 binaries are **not** probed or integrated (none present in sandbox). |
| Prediction targets registry | V | PET targets (`pet_mass_loss`, `tpa_release`, `mhet_release`) require polymer material; oligomer assays ineligible. Endpoint contains-rules reject TPA+MHET ambiguity. |
| Prediction dataset builder | V | Immutable versioned datasets, unit conversion recorded, replicate aggregation, eligibility gates persisted. |
| Feature groups A–H ablation configs | V | Conditions/descriptors/embedding/structure blocks already formalised. |
| Regressor catalogue | V/P | Dummy×2, Ridge, ElasticNet, RF, ExtraTrees, SVR, HistGB, CatBoost*, XGBoost*, GP (*optional extras). Missing: Bayesian linear, MLP neural, soft-voting ensemble (added Phase 5). No Optuna/search provenance layer (added Phase 5 with sklearn search + trial history). |
| Uncertainty / conformal / evaluation | W | Present under `prediction/uncertainty`, `prediction/evaluation`; not re-audited line-by-line in Phase 0. |
| Active learning candidates + acquisition | W | Uncertainty, disagreement, novelty, cluster scarcity, knowledge-gap signals. |
| Active-learning simulation | P | True-label reveal, fixed hidden evaluation, `inconclusive` below 12 proteins/20 obs. Strategies: random/uncertainty/diversity/combined. Missing: committee disagreement and transparent Pareto multi-objective selection (added Phase 6). |
| Knowledge graph / evidence integration | W | Present; out of scope for re-verification this phase. |
| Autonomous research subsystem | W | Present with governance/review states; preserved unchanged. |
| Reproducibility bundle | W | Present (`reproducibility/bundle.py`); Phase 7 extends manifest with hardware/experiment identity. |
| API (FastAPI) | V | Routers exercised by API unit tests (258 unit tests pass, below). |
| CLI (Typer) | V | `datasets import-pazy-assays`, sync, embeddings, prediction, active-learning commands exist. Preserved; new commands are additive. |
| Frontend (React/Vite) | W | `frontend/` builds with `tsc -b && vite build`; node v22 available in sandbox but frontend changes are deferred (Phase 9) — no dashboard claim is made in this audit. |
| Docker / compose | W | Present under `docker/`, `compose/`; Docker explicitly not assumed available on HPC clusters (Phase 7 adds Apptainer templates). |
| Dependencies (`pyproject.toml`) | W | Core deps lean; model frameworks are optional extras (`protein`, `structure`, `prediction`, `modeling`, `boltz`, `openfold3`). Note: `boltz` extra conflicts with `structure` biopython pin (hash-level) — documented hazard, unchanged. |
| Benchmarks | M | No HPC benchmark suite existed; Phase 7 adds `hpc/benchmarks/` (fixture-model measurements labelled synthetic). |
| HPC execution (scheduler, sharding, hardware discovery) | M | No `hpc/` subsystem, no Slurm templates, no hardware discovery. Phase 7 creates them; sandbox has no GPU/Slurm (`nvidia-smi`, `sbatch`, `apptainer`, `mmseqs`, `foldseek` all absent — verified by `which`). |

## Critical Phase 1 findings: PAZy v4.2 parser defects

Comparing `parse_pazy_assay_payload` with the **official populated v4.2 example**:

1. **Measurements are dropped.** Official measurement objects use
   `metric_type` + `analyte`; the parser only looks for
   `endpoint|measure|property|outcome|name`. Result: the official example parses to
   **0 experiments**. This is the highest-impact scientific defect in the repository.
2. **Assay-level `substrate` ignored.** Official assays carry `"substrate": "PET"`;
   the parser only reads `material.name|material|substrate|...`, so substrate
   abbreviation/name resolution fails for official records.
3. **`material_category` can be inferred from `form`.** `_material_category` falls back
   to the `form` field (e.g. `film` → polymer via `MaterialCategory.from_label`).
   Form is a physical presentation, not a material category; official records always
   carry explicit `material_category`, and any inference must be labelled as such.
4. **`degradation_chemistry` shape mismatch.** Officially a **list** of
   `reaction_type/bond_type/evidence_level/...` objects; parser expects a dict with
   `products`, so chemistry evidence is lost (only raw_payload preserved it).
5. **`detection_methods` shape mismatch.** Officially `[{method, role}]`; parser stores
   `str(list)` — technically preserved, not structured.
6. **Measurement metadata not modelled.** `qualifier`, `categorical_result`,
   `reported_result`, `uncertainty_value/type`, `replicate_n(_reported)`,
   `value_is_digitized` have no fields anywhere in schema/DB — they survive only
   inside `raw_payload`. Categorical-only results (value null, e.g. `positive`) are
   currently skipped entirely when no endpoint key exists.
7. **Protein-level fields partial.** `protein_name` read; synonyms may be objects
   `{name, synonym_type, source_doi, source_database}` (handled downstream by the
   `ProteinRecord` validator, but the importer keeps raw objects);
   `reference_role`, `supporting_types`, per-assay `is_representative`,
   `representative_group`, material fields (`reported_name`, `polymer_architecture`,
   `degree_of_polymerization(_reported)`, `form`, `morphology`,
   `crystallinity_percent`, `mw/mn_value+unit`, `dispersity_mw_mn`,
   `molecular_weight_reported`, `supplier`, `thickness/particle_size/surface_area`
   value+unit, `dimensions`, `pretreatment`, `pretreatment_steps[]`) and condition
   fields (`temperature_reported`, `enzyme_amount_*`, `enzyme_preparation`,
   `enzyme_features`, `substrate_amount_*`, `substrate_concentration_*`,
   `reaction_volume_*`, `agitation_mode/speed_rpm`, `buffer`,
   `additional_conditions`) survive only opaquely in `conditions` /
   `substrate_properties` JSON — preserved, but not first-class or auditable.
8. **No unknown-field accounting.** Unknown fields are preserved in raw payloads
   (good) but produce no validation warnings (directive requirement 9).
9. **Top-level shape.** Parser requires `records|proteins|data|assays`; the official
   *example file* is a single bare record object. Real dataset downloads use the
   `records` wrapper, so both shapes must be supported explicitly.

## Test baseline (executed in this audit)

Environment had to be provisioned first: bare Python 3.11.2 with no packages; core +
test dependencies installed (`numpy pandas scikit-learn pydantic sqlalchemy fastapi
typer httpx biopython networkx yaml scipy pytest …`, ruff/mypy). Torch/transformers
deliberately **not** installed (mock/fixture CI policy).

```
PYTHONPATH=src python3 -m pytest tests/unit -x -q
→ 258 passed, 9 skipped, 1 warning (32.8 s)
```

Skips: torch ×4, transformers ×1 (embedding adapters), catboost ×1, xgboost ×1,
plus 2 further import-guarded skips. Integration suite (8 files) not run in Phase 0;
run from Phase 1 onward.

## Inefficiencies / duplication noted (not fixed in Phase 0)

- `generate_embeddings_batch` iterates proteins sequentially despite adapters exposing
  `embed_batch` → padded-batch under-use; fixed by the HPC batched worker (Phase 7),
  service API preserved.
- PAZy assay importer duplicates substrate-abbreviation logic that also exists in
  `prediction/data/builder.py::_substrate_abbreviation`; Phase 1 keeps importer-side
  resolution (assay `substrate` is authoritative) and documents the split.
- `sources/pazy/client.py` and `datasets/importers/pazy_assays.py` both define
  `PAZY_ASSAY_DATASET_URL`/`PAZY_ASSAY_FILENAME` constants — harmless duplication,
  left untouched.

## Scientific weaknesses carried forward as risks

- Any dataset built from official PAZy downloads **before** the Phase 1 fix would have
  silently excluded official-format measurements. Pre-fix datasets must be rebuilt,
  not patched.
- PET *polymer* regression eligibility already depends on `material_category` +
  target registry (correct), but with defect 3 a `form`-based inference could have
  mislabelled material category. Phase 1 removes `form` from category inference.
- No real-data counts (PET polymer observations/proteins/publications/clusters) can
  be stated until a real PAZy download is ingested; the sandbox cannot reach
  `pazy.eu` directly. Phase 2 therefore ships the audit tooling and reports
  `unavailable` honestly rather than fabricating counts.

## Verdict

The platform is a genuine, tested multi-subsystem research codebase with sound
evidence-governance invariants. The critical path is data correctness (Phase 1),
then real-data baseline (Phase 2), model registry (Phase 3), HPC batched execution
(Phase 7). No existing subsystem was found that must be deleted; the PAZy importer
is repaired in place with backward-compatible behaviour for legacy fixtures.
