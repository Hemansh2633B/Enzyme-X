# API — `/api/v1/prediction/*`

Start the server with `enzyme-x serve` (or `uvicorn enzyme_x.api.main:app`).
Interactive docs at `/docs`. All responses are JSON; service errors map to
400 (`EnzymeXError`) / 404 (`NotFoundError`) with a `detail` message —
tracebacks are never returned. Training and dataset builds run
synchronously in-request (fine for literature-scale data; the CLI is the
safer choice for very large jobs).

## Endpoints

| Method & path | Purpose |
|---|---|
| `GET /prediction/targets` | sync + list target registry |
| `GET /prediction/audit` | stored-experiment readiness audit |
| `POST /prediction/data/import-pazy` | download (verified) + import latest PAZy archive |
| `POST /prediction/datasets/build` | build versioned dataset `{target_key, aggregation, embedding_model_name?, cluster_threshold?}` |
| `GET /prediction/datasets?target_key=` | list datasets |
| `GET /prediction/datasets/{id}` | one dataset (eligibility, exclusions, provenance) |
| `POST /prediction/training-runs` | train suite (see payload below) |
| `GET /prediction/training-runs?target_key=&limit=` | retained runs |
| `GET /prediction/training-runs/{id}` | one run incl. metric detail |
| `GET /prediction/models?target_key=&status=` | registered models |
| `GET /prediction/models/{id}` | model manifest (domain reference omitted) |
| `POST /prediction/models/champion` | `{target_key, metric}` → register+promote best run |
| `POST /prediction/models/{id}/promote` | promote registered model (incumbent archived) |
| `POST /prediction/predict` | serve a prediction (below) |

## Train payload

```json
{
  "target_key": "tpa_release",
  "model_keys": ["ridge", "random_forest"],
  "feature_config_ids": ["E_descriptors_conditions"],
  "split_strategy": "sequence_cluster",
  "target_transform": "identity",
  "seed": 42,
  "n_splits": 5,
  "locked_test_fraction": 0.25,
  "evaluate_locked_test": false,
  "alpha": 0.1
}
```

`dataset_id` / `dataset_version` optionally pin the dataset (default:
latest for the target). A `not_eligible` dataset returns
`status: not_eligible` with gate reasons instead of an HTTP error — the
readiness finding is the response.

## Predict payload & response

```json
POST /prediction/predict
{
  "protein_id": "A0A0K8P6T7",
  "target_key": "tpa_release",
  "conditions": {"temperature_c": 30.0, "ph": 7.0, "duration_hours": 24.0,
                 "assay_method": "HPLC", "material_category": "polymer"}
}
```

`protein_id` accepts internal id or UniProt accession; `model_id` may
replace `target_key` (else the target's champion is used). Conditions are
all optional — missing values are imputed by the model's fitted pipeline
and reflected in the domain assessment; no standard conditions are
assumed. Response includes `prediction`, canonical `unit`, conformal
`interval {lower, upper, half_width, alpha, method}`, `ensemble_std`
(forests only), `domain` status block, warnings, registration-time OOF
metrics, and the standing disclaimer that this is a computational
prediction, not experimental evidence. Every call is audit-logged to
`prediction_logs`.
