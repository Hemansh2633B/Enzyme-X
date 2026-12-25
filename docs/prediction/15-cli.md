# CLI — `enzyme-x prediction …`

Exit codes: `0` success; `1` handled failure (including `not_eligible`
training) with a clean message — Phase 3 commands never dump tracebacks
for expected errors. Requires `init` first (applies migration
`3ec3d483934f`).

## Discover & audit

```bash
enzyme-x prediction targets     # registered targets (synced to DB)
enzyme-x prediction audit       # stored-data readiness counts (JSON)
```

## Data

```bash
enzyme-x prediction data import-pazy
enzyme-x prediction data build --target tpa_release [--aggregation mean] [--embedding-model esm2]
enzyme-x prediction data list [--target tpa_release]
enzyme-x prediction data show <dataset-id>
```

`build` prints the full summary JSON: status, gate reasons, exclusion
counter, coverage. Treat `not_eligible` as the answer about current data,
not as an invitation to lower gates silently — gates are settings
(`ENZYME_X_PREDICTION_MIN_*`) and changing them is a documented
methodology decision.

## Train & compare

```bash
enzyme-x prediction train --target tpa_release \
  --models dummy_mean,ridge,random_forest,hist_gradient_boosting \
  --configs A_conditions_only,B_descriptors_only,E_descriptors_conditions,F_embedding_conditions \
  --strategy sequence_cluster \
  --locked-test-fraction 0.25 --evaluate-locked-test
enzyme-x prediction runs --target tpa_release --limit 20
```

Output table shows OOF RMSE/MAE/R² per run. `--strategy random` works but
prints the diagnostic warning and those runs cannot be registered.
Exit code 1 with `NOT ELIGIBLE: […]` when gates fail.

## Models & prediction

```bash
enzyme-x prediction models list [--target tpa_release] [--status champion]
enzyme-x prediction models show <model-id-or-key>
enzyme-x prediction models champion --target tpa_release --metric rmse
enzyme-x prediction models promote <model-id>
enzyme-x prediction models predict <model-id> --protein A0A0K8P6T7 \
  --temperature-c 30 --ph 7 --duration-hours 24 --assay-method HPLC
```

`predict` prints JSON: prediction + canonical unit, conformal interval,
ensemble std (forests), applicability-domain block, warnings, and the
not-experimental-evidence disclaimer. Condition flags mirror the API;
`--duration-value/--duration-unit` and `--enzyme-value/--enzyme-unit`
are converted through the same unit layer as dataset builds.
