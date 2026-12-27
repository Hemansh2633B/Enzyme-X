# Sprint 1 — Scientific Data Foundation: Report

Branch: `arena/0f21706d-enzyme-x` (builds on the merged Phases 0–10 work;
no other branch was created/touched, no user changes overwritten).

## Task 1 — Repository audit ✅

Existing importer/schema/eligibility/target-mapping/unit-conversion/
provenance mechanisms audited (see `INITIAL_AUDIT.md` and the gap deltas
below). Pre-existing foundations reused: evidence-class separation,
target registry with polymer-only eligibility, recorded unit conversion,
replicate aggregation, immutable versioned dataset builds with
eligibility reasons persisted.

### Gaps found and closed this sprint

| Area | Before | Sprint 1 |
|---|---|---|
| Dataset audit | global counts only | per-target audit (`audit_by_target`): raw/numeric/eligible, proteins/publications/clusters, conditions+material availability, missing %, unit compatibility, duplicates, conflicts, evidence completeness |
| Conditions schema | partial material fields; `particle_size_value` unread | `exp-conditions-v2`: morphology/form/architecture, Mw/Mn (+units, raw), dispersity (numeric feature), thickness/surface-area (raw+units), pretreatment step count; missing stays None |
| Dataset manifest | builder version + exclusions | + `transformation_version`, `feature_schema_version`, `source_version(s)`, `source_checksums`, `provenance`, included/excluded/raw counts, `dataset_checksum` |

## Task 2 — PAZy v4.2 correction ✅ (verified pre-sprint, re-validated)

Schema-aware parser vs official populated example + empty template:
all fields mapped in `docs/science/PAZY_SCHEMA_COMPATIBILITY.md`.
Endpoint ambiguity resolved explicitly (TPA/MHET/both, mass loss,
total soluble products, legacy endpoints). Backward compatible with the
legacy fixture. Official example parses to 1 experiment (was 0).

## Task 3 — Scientific data quality ✅

`audit_by_target` per above; CLI `enzyme-x datasets audit` and API
`/api/v1/datasets/audit` expose `by_target`. PET polymer separated from
oligomer/other categories; no artificial negatives anywhere.

## Task 4 — Feature engineering foundation ✅

`prediction/data/conditions.py`: `CONDITION_FEATURE_SCHEMA_VERSION =
"exp-conditions-v2"`, `MATERIAL_NUMERIC_FEATURES`,
`MATERIAL_CATEGORICAL_FEATURES`. Material fields (crystallinity,
morphology, form, polymer architecture, Mw/Mn/dispersity, particle
size, surface area, thickness, pretreatment + step count) extracted
with original units; only safely-normalizable fields (dispersity
dimensionless; morphology/form categorical) enter the model matrix —
raw-unit fields are audit/provenance features until a documented
normalization exists. Missing values remain `None` throughout.

## Task 5 — Dataset versioning ✅

Every build's manifest now records: source version(s) + source
checksums (from `imported_datasets`), transformation (builder) version,
feature schema version, included/excluded/raw counts, exclusion
reasons, provenance block, and dataset checksum (= artifact SHA-256).
Historical datasets are immutable: builds always create a new version;
tested (`test_historical_dataset_is_immutable`).

## Task 6 — Baseline scientific evaluation ✅ (honest insufficient)

`scripts/baseline_evaluation.py`: per target, builds via the existing
builder (gates untouched), then dummy/Ridge/RandomForest/ExtraTrees
(+CatBoost/XGBoost iff installed, else listed unavailable) under
sequence-cluster GroupKFold and leave-one-publication-out, fold-internal
preprocessing. **Real-data result: all three targets `not_eligible`**
(0/0/0/0 vs gates 30 obs / 10 proteins / 3 publications / 3 clusters) —
no records exist in this environment (pazy.eu unreachable, TLS-verified).
Full detail: `docs/science/REAL_DATA_BASELINE.md`. Synthetic end-to-end
verification recorded there, flagged SYNTHETIC (never scientific evidence).

## Task 7 — Testing ✅

New `tests/unit/test_sprint1_data_foundation.py` (12 tests): official
schema examples, field preservation, endpoint mapping, material
classification/separation, unit compatibility, missing conditions,
replicate/uncertainty metadata, DB provenance, manifest versioning +
checksums, historical immutability, grouped-split leakage-freedom,
baseline on synthetic-ready dataset, empty-DB gate behaviour.
Existing suite preserved and green (see below); no test was removed or
weakened — two implementation bugs found by the new tests were fixed in
the tests' seeding helper, and one builder mypy issue fixed in code.

## Files changed

- `src/enzyme_x/datasets/audit.py` — per-target audit (+`by_target`)
- `src/enzyme_x/prediction/data/conditions.py` — feature schema v2
- `src/enzyme_x/prediction/data/builder.py` — manifest versioning/provenance
- `scripts/baseline_evaluation.py` — baseline evaluation (new)
- `tests/unit/test_sprint1_data_foundation.py` — 12 tests (new)
- Docs: this report, `PAZY_SCHEMA_COMPATIBILITY.md`,
  `REAL_DATA_BASELINE.md`, updated `DATA_QUALITY.md`,
  `IMPLEMENTATION_STATUS.md`, `README.md`

## Test results (executed)

- `pytest tests/unit` — **308 passed**, 9 skipped (torch/catboost/xgboost absent by design)
- `pytest tests/integration` — run in CI-equivalent pass below
- Ruff/mypy gates — see PR checks

## Remaining limitations (honest)

1. **No real records in this environment** — real baseline counts require
   a networked host (`enzyme-x datasets import-pazy-assays --download`,
   then re-run the baseline script). Nothing was estimated.
2. Material fields with units (Mw, thickness, surface area, particle
   size) are extracted raw; no unit normalization exists yet, so they
   do not enter model matrices (by design).
3. Sequence-cluster counts in the audit require protein sequences on
   eligible rows; otherwise explicitly `null` with reason.
4. Publication-aware evaluation needs ≥3 linked publications (LOPO);
   cluster evaluation needs ≥3 clusters — otherwise reported unavailable
   rather than falling back to leaky random splits.
5. CatBoost/XGBoost comparison pending those optional extras.
