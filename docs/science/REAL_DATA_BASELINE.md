# Real-Data Baseline (Sprint 1, Task 6)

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
