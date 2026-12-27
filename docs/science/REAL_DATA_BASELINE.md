# Real-Data Baseline (Sprint 1, Task 6)

> **Sprint 8 reconciliation:** the canonical scientific status is
> [ENZYME_X_EVIDENCE_STATUS.md](ENZYME_X_EVIDENCE_STATUS.md). The
> sandbox result immediately below is historical (empty sandbox DB);
> corpus availability is superseded by the Kaggle section in this
> document and by the canonical status. Nothing here was deleted.

Tool: `scripts/baseline_evaluation.py` — builds versioned datasets with
the existing builder (eligibility gates **never relaxed**), then, only
for `ready` datasets, compares dummy_mean / Ridge / RandomForest /
ExtraTrees (+ CatBoost/XGBoost iff installed) under sequence-cluster
GroupKFold and leave-one-publication-out evaluation, with fold-internal
imputation/encoding/scaling (no leakage). Insufficient targets report
exact missing evidence.

## Real-data result in this environment: INSUFFICIENT (0 records)

Executed 2026-12-27 against this sandbox's database (no PAZy download
has ever succeeded here — `pazy.eu` is outside the sandbox network
allowlist; direct download attempts fail with TLS EOF, verified):

| Target | Raw | Eligible PET polymer | Dataset | Baseline |
|---|---|---|---|---|
| `pet_mass_loss` | 0 | 0 | `not_eligible` | `insufficient_data` |
| `tpa_release` | 0 | 0 | `not_eligible` | `insufficient_data` |
| `mhet_release` | 0 | 0 | `not_eligible` | `insufficient_data` |

Exact gate reasons (identical for all three, thresholds in parentheses):
`insufficient_aggregated_observations:0<30`,
`insufficient_independent_proteins:0<10`,
`insufficient_linked_publications:0<3`,
`insufficient_sequence_clusters:0<3`.

**No predictive-success claim is made for any target.** This is the
correct scientific outcome for missing evidence — gates were not lowered.

To establish the real baseline on a networked host:

```bash
enzyme-x datasets import-pazy-assays --download   # checksum-verified
PYTHONPATH=src python3 scripts/baseline_evaluation.py
enzyme-x datasets audit                           # per-target quality audit
```

## Fixture audit (official PAZy v4.2 example + legacy fixture — not data)

- Official example: 1 measurement, endpoint
  `total_soluble_pet_products_concentration` → maps to **no** polymer
  target (distinct endpoint, by design).
- Legacy fixture (3 records): `pet_mass_loss` 1 eligible,
  `tpa_release` 1 eligible, `mhet_release` raw 1 / eligible 0
  (oligomer assay correctly separated).

## Synthetic pipeline verification (SYNTHETIC — software test only)

The full script path was verified end-to-end on a seeded synthetic
database (6 proteins × 2 publications, `source=synthetic_test`, gates
explicitly lowered **for that throwaway DB only** via env overrides):
`tpa_release` built `ready`, evidence class flagged `synthetic`,
cluster-GroupKFold MAE — dummy 0.204, Ridge 0.193, RandomForest 0.213,
ExtraTrees 0.219 (n=12 aggregated observations; meaningless
scientifically, included only as plumbing evidence). Leave-one-
publication-out was unavailable (<3 publications) and reported as such.
CatBoost/XGBoost were not installed; the script lists them under
`optional_models_unavailable` instead of substituting silently.

Unit-level equivalent: `tests/unit/test_sprint1_data_foundation.py`
(`test_baseline_evaluation_on_synthetic_ready_dataset`,
`test_grouped_splits_are_leakage_free` — asserts cluster-disjoint folds).


## Kaggle real-data run (2026-12-27, measured — supersedes the sandbox result above for corpus availability)

Host: Kaggle 2× Tesla T4 notebook (see `docs/hpc/PERFORMANCE_BENCHMARKS.md`
for full discovery snapshot). Staged driver:
`scripts/kaggle_t4_run.py` (`docs/runbooks/KAGGLE_T4_TESTING_GUIDE.md`).

### Stage 2 — corpus

PAZy assay import: **12,201 records** retrieved/created, 0 errors, all
`pazy_assay` / `experimental` (polymer 11,737; oligomer 464). Condition
presence: temperature 11,823; pH 11,538; duration 11,491; enzyme
concentration 7,249. Target-mapping preview: `tpa_release` 368,
`mhet_release` 316, `pet_mass_loss` 176; `unmapped:ambiguous_endpoint_tpa_and_mhet`
4,975 (combined-products endpoints correctly not mapped to a single
target); `unmapped:no_target_definition_for_endpoint` 6,020; unsupported
substrates PUR 115 / PBAT 98 / PEF 98 / PBS 25 / PLA 6 / PHA 4.

### Stage 3 — sequences + embeddings (GPU)

PAZy assay stubs are sequence-less by design; sequences were filled by
`enzyme-x sync pazy` (REST merge by PAZy id). UniProt enrichment was
skipped after systematic HTTP 500 retries from `rest.uniprot.org`.
ESM2 embeddings: execution `9807f78b-4a75-4692-9d23-8e0c10522d14`,
model `facebook/esm2_t33_650M_UR50D` (1280-dim, fp16, CUDA),
**317 proteins embedded, 0 failed**. (Two earlier failed executions from
the sequence-less-stub diagnosis remain in history, preserved.)

### Stage 4 — `tpa_release` dataset + training

Dataset v1 (`948bb0ac…`, artifact checksum `944960e9…`): **190 obs /
41 proteins / 31 publications**, 203 exclusions with recorded reasons
(top: `substrate_not_supported:PBAT`, `unknown_unit:*` incl.
`mmol/mol enzyme`, `mg TAeq h^-1 mg enzyme^-1`, `mg`, `µmol/mL`,
`dimension_mismatch`, `non_numeric_or_missing_value`); 190 replicate
groups; descriptors computed on the fly for all rows.

Leakage audit (`sequence_cluster`): verdict `no_critical_leakage`,
but split **not clean** — publication straddle counts 4/3/4/3/1 across
folds (high severity, expected for that strategy); all 190 rows lack
`publication_year` (chronological splitting unavailable).

Training (`E_descriptors_conditions`, identity transform, locked test
15% reserved, never used for selection):

| Strategy | Model | RMSE (OOF) | MAE (OOF) | R² (OOF) |
|---|---|---|---|---|
| combined_strict | ridge | 24.88 | 11.83 | −18.76 |
| combined_strict | hist_gradient_boosting | 7.288 | 4.111 | −0.695 |
| combined_strict | random_forest | 6.267 | 2.660 | −0.253 |
| sequence_cluster | hist_gradient_boosting | 7.639 | 3.580 | −0.378 |
| sequence_cluster | ridge | 58.10 | 19.14 | −78.73 |

**Finding:** under both grouped strategies every model has R² ≤ 0 —
descriptors+conditions show no generalization evidence on this
190-row dataset yet. Ridge extrapolates badly (target-scale
sensitivity); tree models sit near a mean predictor. This is reported
as measured; no eligibility gates were relaxed and the locked test was
not tuned on. The first post-fix training attempt failed on all models
(`cond_material_form` strings reaching the median imputer — fixed in
`3166e07`); those failed runs are retained in `training_runs`.

### Stage 5 — retrospective active-learning benchmark (real data)

Benchmark `ea04857098edc3c9` (27 evaluations = 9 strategies × seeds
42/43/44, persisted to `acquisition_evaluations`), target
`tpa_release`. Lower is better for both metrics; `vs_random` positive
means the strategy beat random:

| Strategy | Final MAE | vs random | AUC (norm.) | vs random |
|---|---|---|---|---|
| random | 2.330 | — | 2.458 | — |
| knowledge_gap | 1.384 | +0.946 | 1.413 | +1.045 |
| committee | 2.133 | +0.196 | 1.627 | +0.830 |
| expected_improvement | 2.199 | +0.130 | 1.667 | +0.791 |
| uncertainty | 2.739 | −0.409 | 1.841 | +0.616 |
| cost_aware | 2.566 | −0.236 | 1.961 | +0.497 |
| combined | 2.750 | −0.420 | 1.835 | +0.623 |
| diversity | 2.777 | −0.448 | 1.491 | +0.967 |
| pareto | 3.141 | −0.811 | 1.946 | +0.512 |

**Finding:** the simulator is estimable on real data (not
`inconclusive`). Every strategy improves normalized AUC over random
and `knowledge_gap` is best on both final MAE and AUC, but
uncertainty/diversity/combined/pareto/cost_aware finish with worse
final MAE than random. At 190 rows / 41 proteins / 3 seeds this is
directional and noise-dominated — **no strategy win is claimed**.

### Live-run pipeline fixes (each with regression test)

- `e516ac2` — Kaggle Stage 2 runs `enzyme-x init` before first import
  (fresh DB had no tables).
- `c894fd3` — PAZy importer harvests UniProt accessions from synonyms
  only when explicitly UniProt-attributed; Stage 3 syncs sequences
  before embeddings.
- `3c22d99` — PAZy client tolerates nested `strain` objects from the
  live API instead of crashing the sync.
- `39d4dea` — duplicate UniProt accession across PAZy entries (21/153
  → `Q6A0I4`, different sequences): accession stays with first owner,
  conflict recorded, sequence still ingested.
- `3166e07` — categorical conditions (`morphology`, `material_form`)
  classified by construction from `CONDITION_CATEGORICAL_FEATURES`.

Artifacts: `kaggle_summary.json` (Stage 6) and
`hpc/reports/benchmark_suite.json` in the Kaggle working dirs.
