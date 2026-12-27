# Implementation Status (living document)

Last updated: 2026-12-27 · Branch `arena/0f21706d-enzyme-x` · Base `fff86e5`

Evidence classes used throughout: **EXPERIMENTAL** (measured/stored),
**LITERATURE** (reported), **COMPUTATIONAL** (predicted), **HYPOTHESIS**
(generated), **SYNTHETIC** (software-test data). Benchmarks below are
SYNTHETIC unless stated otherwise.

## Sprint 6 — Autonomous research + advanced active learning ✅ implemented locally (real-data benchmark inconclusive)

See `docs/hpc/SPRINT_6_FINAL_REPORT.md`. Delivered: EI/cost-aware/
family-collapsed-committee/gap-v2 acquisition + batch constraints;
retrospective simulator v2 (component-disjoint independent evaluation,
label-free CandidateView isolation proven by test, 9 strategies ×
multi-seed learning curves, persisted evaluations); research cycle
stages over the EGIR orchestrator; iteration manager lifecycle
(create/pause/resume/budget-enforced start/export); plateau detection
+ proposals-only self-improvement; HPC workload submission with prior
budget checks; sealed research reports + confound-flagged iteration
comparisons; additive migration `d6e7f8a9b0c1` (3 tables); CLI
(`active-learning benchmark|compare|explain`, `research loop …`),
APIs, dashboard centres. **No real-data AL benchmark exists** (corpus
empty); synthetic fixture: all strategies ≈ random within noise —
reported, not spun. Per-component statuses below are never combined.

## Sprint 4+5 — HPC engine + advanced scientific ML ✅ implemented locally (GPU/Slurm/multi-node unverified)

See `docs/hpc/SPRINT_4_5_FINAL_REPORT.md`. Delivered: hardware discovery
v2, resource planner, scheduler abstraction (local + Slurm, fake-tested),
task identity + sealed artifact manifests, checkpoint/resume executor,
workflow DAG runner (demo + research chain), job store/telemetry,
CPU-parallel budgets, measured benchmark suite (CPU scaling S=1.38×@2
workers on this 2-CPU sandbox; GPU/multi-node arms honestly unavailable);
ML catalogue additions (kernel ridge, Huber, Matern GP, stacking,
OOF blending, multi-task heads), 13 fusion configurations, Optuna
(optionally installed; group-CV objective, locked test excluded, nested
evaluation), chronological splits, leakage audit, conformal audit +
group-disjoint/cross-conformal + coverage reports, Mahalanobis/kNN
applicability signals, experiment manifests + equivalence-checked
comparison + guarded replay. Per-component statuses below are never
combined. **Nothing is GPU-benchmarked, HPC-benchmarked or scientifically
validated** — no GPU/cluster/corpus in the sandbox.

## Sprint 2+3 — Foundation models, structural intelligence, multimodal profiles ✅ implemented (verification fakes; real inference gated)

See `docs/hpc/SPRINT_2_3_FINAL_REPORT.md`. Delivered: typed model registry
(code/weights licences separated, download-free probes, `models` CLI);
Biohub ESMC (300M/600M/6B) + ESM3-open (MIT) adapters; batched embedding
engine with content-addressed cache identity; ESMFold2/-Fast adapters;
AlphaFold 3 external runner (operator checkout; parameters never fetched);
Chai-1 interaction hypotheses; BioNeMo NIM provider; OpenFold3 seeds +
confidence; structural tools (Foldseek/DSSP/FreeSASA/HMMER/InterProScan)
with versioned feature sets (pLDDT vs B-factor namespaces); multimodal
profiles with auditable fusion; Phase J ablation harness. Tests: 42 new
foundation unit + 14 service/CLI/API; full unit 350 passed, integration 54
passed. **Honest status: nothing Real-inference-tested or
Scientifically-benchmarked** (no GPU/torch/weights/HF access in sandbox;
empty experimental corpus) — see `docs/models/MODEL_AVAILABILITY.md`.

## Sprint 1 — Scientific data foundation ✅ complete (2026-12-27)

See `docs/hpc/SPRINT_1_REPORT.md`. Delivered: per-target data-quality
audit (`audit_by_target`, CLI + API `by_target`); material feature
schema `exp-conditions-v2`; dataset manifest versioning (source
version/checksums, transformation + feature-schema versions, counts,
dataset checksum); baseline evaluation script with cluster/publication-
aware splits. **Real-data baseline: all targets insufficient** (0 records
in this sandbox — pazy.eu unreachable; exact gate reasons in
`docs/science/REAL_DATA_BASELINE.md`). Tests: 12 new
(`test_sprint1_data_foundation.py`); unit suite 308 passed.

## Phase 0 — Repository audit ✅ complete

- `docs/hpc/INITIAL_AUDIT.md` written; every component classified.
- Baseline: `pytest tests/unit` → **258 passed, 9 skipped** (torch/transformers/
  catboost/xgboost absent by design in CI sandbox).
- Sandbox probe: 2 CPUs, ~4 GiB RAM, **no GPU, no Slurm, no Apptainer, no
  mmseqs/foldseek/dssp, no `run_openfold`, no `boltz`** — all later phases
  were scoped to what is honestly verifiable here.

## Phase 1 — PAZy v4.2 correction ✅ complete

Changed: `datasets/importers/pazy_assays.py` (schema-aware rewrite),
`core/schemas.py` + `database/models.py` + Alembic
`c41a9e02d7b4_add_pazy_v42_measurement_fields` (additive columns),
`services/ingestion.py`, `api/schemas.py`, `core/enums.py`
(`pazy-assay-v4.2-1`), `datasets/validation.py`.

Verified against the **official populated v4.2 example** (vendored fixture):
1 experiment parsed (previously 0), endpoint
`total_soluble_pet_products_concentration` kept distinct from TPA/MHET/mass
loss; uncertainty 8.2 SD, replicate n=3, `value_is_digitized=false`,
crystallinity 8.5%, Mw/Mn/dispersity, pretreatment steps, full conditions
preserved; unknown fields warned + counted, never discarded; `form` no
longer misused as material category; empty template → 0 experiments;
legacy fixture backward-compatible. Tests: `tests/unit/test_pazy_v42.py` (9).

## Phase 2 — Real dataset & baseline ⚠️ tooling complete, real download blocked

- `datasets/audit.py` (`summarize_experiments`, `audit_database`) +
  CLI `enzyme-x datasets audit`: counts polymer-target eligibility,
  proteins, publications, digitised/categorical/uncertainty coverage and
  condition missingness. Verified on fixtures (oligomer MHET correctly
  0 polymer-eligible) and by unit test.
- **Blocker (honest):** this sandbox cannot reach `pazy.eu` directly
  (allowlist), so **no real-dataset counts are claimed**. Run
  `enzyme-x datasets import-pazy-assays --download` then
  `enzyme-x datasets audit` on a networked host to establish the baseline;
  pre-Phase-1 datasets must be rebuilt, not patched.

## Phase 3 — Protein model registry ✅ complete (superseded by Sprint 2/3 typed registry above)


- New `src/enzyme_x/model_zoo/` (`registry.py`, `esmc.py`): unified cards for
  ESM-2 family, ProtT5, SaProt, ESMC-300M/600M/6B (implemented-gated),
  ESM3-SM-open + AMPLIFY (evaluated-not-integrated, with reasons),
  structure/interaction/design/dynamics cards. `probe_model()` reports local
  availability without downloads. Tests: `tests/unit/test_model_zoo.py` (10).
- ESMC adapter loads lazily via the Biohub `esm` package and fails loudly
  (`ModelNotInstalledError`) when absent. **Not executed here** (no package,
  GPU or weights) — `verified_here=False` until a real run is recorded.
- Licence research recorded in `docs/models/MODEL_LICENSING_REGISTER.md`
  (Biohub MIT vs EvolutionaryScale Cambrian conflict flagged, not resolved
  by assertion).

## Phase 4 — Structural intelligence ⚠️ partial (honest gating)

- Existing RCSB/AlphaFold-DB/OpenFold3/Boltz-2 paths preserved and carded.
  ESMFold2/2.1 carded as the fast-structure candidate (implemented-gated:
  needs `esm` package + GPU; no runner shipped until a smoke run exists).
  Official AlphaFold 3 deliberately **not** integrated (weight terms).
- Foldseek/MMseqs2/DSSP/FreeSASA: probed by `hpc.hardware` discovery;
  binaries absent here, so no new descriptor claims. See
  `docs/science/STRUCTURAL_ANALYSIS.md`.

## Phase 5 — Regression & validation ✅ catalogue/search complete

- Added `bayesian_ridge`, `mlp_regressor`, `voting_ensemble` to the existing
  catalogue (all previous models retained; feature-group ablations A–H
  unchanged).
- `prediction/models/search.py`: seeded randomized search over documented
  spaces with full trial history; training-data-only by contract.
  Tests: `tests/unit/test_phase56_regression_pareto.py` (part).

## Phase 6 — Active learning ✅ Pareto + committee complete

- `active_learning/acquisition/pareto.py`: transparent non-dominated-front
  selection (no arbitrary weighted sum); wired into `rank_candidates`
  (`strategy="pareto"`, enum added) and the retrospective simulation
  (`strategy="pareto"` with uncertainty+novelty objectives).
- Simulation gains `strategy="committee"` (RF/ExtraTrees/Ridge disagreement).
  Existing strategies and true-label-reveal protocol unchanged.

## Phase 7 — HPC infrastructure ✅ complete (CPU-verified)

- `src/enzyme_x/hpc/`: hardware discovery + resource planner, residue-budget
  batch planning + LPT sharding, artifact-based embedding worker
  (batched, atomic, checksummed, resumable; multi-process shards),
  sealed experiment manifests.
- Top-level `hpc/`: `configs/{cpu,single_gpu,multi_gpu,multi_node}.yaml`,
  Slurm + local templates, Apptainer definition, Snakemake staging,
  `benchmarks/{throughput,scaling,memory,gpu_monitor}.py`.
- Measured (SYNTHETIC, fixture model): ~267 seq/s single worker;
  2 workers 1.95× (efficiency 0.98), 4 workers saturate the 2-CPU sandbox
  (efficiency 0.45). GPU scaling: **unavailable** (no GPU) — see
  `docs/hpc/SCALING_RESULTS.md`. Tests: `tests/unit/test_hpc.py` (10).

## Phase 8 — Advanced research tracks ✅ evaluation complete (gated by design)

RFdiffusion/RFD4-Proteina/ProteinMPNN/LigandMPNN/ESM3-generation/MD are
carded as isolated optional tracks (`evaluated-not-integrated`) with a
full per-tool feasibility assessment in
`docs/science/DESIGN_MD_FEASIBILITY.md` (prerequisites, blockers, exit
criteria, governance). No design/MD pipeline was built — deliberately:
substrate parametrisation and licence/tooling prerequisites are unresolved,
and directive rules forbid placeholder integrations. Availability is
probed live via the registry/hardware discovery.

## Phase 9 — Full integration ✅ complete

- `scripts/end_to_end_example.py` runs parse→audit→embed→train→Pareto→
  manifest end-to-end on SYNTHETIC data (verified; example manifest in
  `hpc/manifests/example-manifest.json`).
- New read-only API: `/api/v1/models/registry`, `/hpc/hardware`,
  `/hpc/plan`, `/datasets/audit` (tests in `test_api_research_ops.py`).
- Dashboard **Models & HPC** tab (`frontend/src/ModelsHpc.tsx`, lazy-wired
  in `App.tsx`): registry probes, discovered hardware, resource plan,
  execution provenance counts, dataset-audit summary — all live API data,
  unavailable capabilities shown as unavailable.

## Phase 10 — Competition demonstration ✅ documented (synthetic-verified)

`docs/hpc/COMPETITION_DEMO.md` ties the scientific/computational/
research-efficiency claims to executable evidence in this repo and lists
the environment-gated gaps explicitly. A GPU-cluster run (real
embeddings, real PAZy download, locked-test evaluation) remains future
work and is itemised in `docs/hpc/EXECUTION_GUIDE.md`.

## Test ledger (this branch)

| Suite | Result |
|---|---|
| `tests/unit` (baseline) | 258 passed, 9 skipped |
| `test_pazy_v42.py` | 9 passed |
| `test_model_zoo.py` | 10 passed |
| `test_phase56_regression_pareto.py` | 5 passed |
| `test_hpc.py` | 10 passed |
| Lint (ruff, touched/new code) | clean |
| mypy (new packages) | clean |
| Full suite (unit + integration) | **346 passed, 10 skipped** |
| mypy (all 154 source files) | clean |
| Frontend `tsc -b && vite build` | ✅ built |
| Wheel build (`python -m build`) | ✅ built; new subpackages included |
| Alembic fresh-DB upgrade to `c41a9e02d7b4` | ✅ applied |
| CLI smoke (`init` → `datasets audit`) | ✅ empty-DB audit JSON |

## Remaining blockers (explicit)

1. Real PAZy download counts — needs a networked host.
2. ESMC/ESMFold2 execution — needs `esm` package + GPU + licence re-verification.
3. GPU scaling numbers — needs GPU hardware.
4. Foldseek/MMseqs2/DSSP descriptors — needs those binaries.
5. ~~Dashboard research views~~ — DONE (Phase 9, Models & HPC tab).
