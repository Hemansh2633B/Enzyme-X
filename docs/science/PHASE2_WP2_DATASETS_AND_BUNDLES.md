# Phase 2 WP2 — datasets and verified bundles

**Status:** offline implementation verified; **real-corpus audits/rebuilds `blocked_live`**.

**Basis:** WP0 `1ff4426`; WP1 `46b7b63`.
**Scope:** existing governed v3 condition semantics, endpoint/unit targets, rate targets, and
versioned artifact export. No real PAZy/Kaggle rows were available.

## Existing implementation validated (not re-invented)

The inherited WP2/v3 implementation is in:

- `src/enzyme_x/prediction/data/conditions.py` — `exp-conditions-v3`, with separate mass, molar,
  and percent loading fields and explicit missing-value/provenance rules;
- `src/enzyme_x/prediction/data/builder.py` — immutable per-target dataset versions, raw-value
  preservation, replicate grouping, rate derivation, and eligibility gates;
- `src/enzyme_x/prediction/targets/registry.py` — separate aromatic and rate targets;
- `src/enzyme_x/prediction/data/endpoint_audit.py` — advisory, per-endpoint audit;
- `src/enzyme_x/reproducibility/artifacts.py` and the `prediction data export-artifacts` /
  `verify-artifacts` CLI commands — checksummed NPZ/table/manifest/datasheet bundles.

`prediction-dataset-2.0.0` is the builder implementation version; `exp-conditions-v3` is the
condition feature schema version. They are different identifiers and are not conflated here.
A new dataset row still receives the next database `version`; no historical dataset was edited.

## Offline validation actually run

Using the frozen WP0 environment and the current working-tree source:

```bash
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/unit/test_wp2_endpoint_recovery.py \
  tests/unit/test_prediction_unit_semantics.py -q
# 73 passed

PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/integration/test_prediction_flow.py -q
# 15 passed, 1 existing StarletteDeprecationWarning

PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/integration/test_repro_artifacts.py -q
# 8 passed
```

These tests use labelled synthetic fixtures. They establish code behavior only, not scientific
performance or corpus coverage.

### Synthetic bundle evidence

One artifact test was rerun with a preserved temporary directory, then the bundle was copied to
`data/phase2-wp2-synthetic/` (ignored by Git; not a committed dataset). Its manifest identifies:

- dataset `3f636f8a-ee3b-427b-adcd-f6f7c9934099`, target `tpa_release`, database version `1`;
- **32 observations / 16 proteins / 3 publications / 16 clusters**;
- `status: ready`, `is_synthetic: true`, `scientific_use: false`;
- `table_format: csv` (the declared fallback in this environment), and `unrecorded:
  [publication_year]`;
- payload checksums: `dataset.npz`
  `747e321bb402c606234bc71d28be3076c2745d421a92595835a56ac489a2c37c`,
  `datasheet.md`
  `e381e4a184d48a734886c0afe60af2caaaa0f0897e89ad1ca2e5040b211f5b82`, and
  `observations.csv`
  `37032aef4e08a53bbf46519580ef1144b87113a555af40d37b8a74c38ea6068f`.

Verification command and result:

```bash
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/enzyme-x \
  prediction data verify-artifacts data/phase2-wp2-synthetic --json
# exit 0; ok: true; all three sha256_matches: true; issues: []
```

This is a synthetic pipeline fixture, **not** a real v3 corpus bundle and not evidence that any
model generalises.

## Real-corpus blocker and exact probe

The real database is absent. A build probe against a new, uninitialized SQLite path was run with:

```bash
ENZYME_X_DATA_DIR=/tmp/phase2-wp2-empty \
ENZME_X_DATABASE_URL=sqlite:////tmp/phase2-wp2-empty/enzyme_x.db \
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/enzyme-x \
  prediction data build --target tpa_release
```

It exited **1** with
`OperationalError: no such table: prediction_targets`; the database remained **0 bytes**. No
`PredictionDataset`, target rebuild, or real bundle was produced. WP0's endpoint and variant audits
also failed on their missing tables and produced no audit JSON.

## Commands required on a host with the real initialized DB

```bash
export ENZYME_X_DATABASE_URL=sqlite:////absolute/path/to/kaggle.db
export ENZYME_X_DATA_DIR=/absolute/path/to/enzyme-x-data

enzyme-x prediction data endpoint-audit --out endpoint_audit.json
enzyme-x prediction data variant-audit --out variant_audit.json

# Each build creates a new database dataset version; record id/version/checksum.
enzyme-x prediction data build --target tpa_release
enzyme-x prediction data build --target tpa_release_rate
enzyme-x prediction data build --target tpa_per_enzyme_rate
enzyme-x prediction data build --target mhet_release_rate
enzyme-x prediction data build --target pet_mass_loss_rate
enzyme-x prediction data build --target aromatic_release_total

# Use the actual dataset id printed by the build; never substitute a synthetic id.
enzyme-x prediction data export-artifacts <dataset-id> --out <bundle-dir> --table-format parquet
enzyme-x prediction data verify-artifacts <bundle-dir>
```

If parquet support is unavailable, use `--table-format csv` explicitly; the manifest must retain
that choice. Eligibility remains **≥30 observations, ≥10 proteins, ≥3 publications, and ≥3
clusters**. No gate was relaxed, no locked test was evaluated, and no real-corpus count is
claimed here.
