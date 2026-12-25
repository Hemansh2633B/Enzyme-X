# Phase 3 overview — reproducible regression & prediction

Phase 3 turns the Phase 1 experimental database and Phase 2 protein
features into a **leakage-safe, reproducible regression subsystem**. It is
not a notebook: every dataset build, training run, registered model and
served prediction is persisted with provenance and can be re-derived
exactly.

## Pipeline at a glance

```
Phase 1 Experiment rows (PAZy, literature)          Phase 2 (cached)
  value / unit / conditions / publication             descriptors · ESM-2 embeddings · structures
        │                                                    │
        └──────────────┬─────────────────────────────────────┘
                       ▼
        prediction data build        (targets §03, units §04, engine §05)
                       ▼
        versioned dataset + observations + manifest (artifact + DB)
                       ▼
        prediction train             (splits §08, models §09, evaluation §10)
                       ▼
        training_runs (OOF metrics, plots, model.pkl, conformal §11)
                       ▼
        prediction models champion   (registry §13, domain reference §12)
                       ▼
        prediction models predict / POST /prediction/predict
        (prediction + conformal interval + applicability-domain status)
```

## Hard rules (enforced in code, not just documented)

- Original measurements are never modified; normalization **adds** a value
  with a recorded conversion method.
- Distinct endpoints/targets are never merged; incompatible or unknown
  units are excluded with reasons, never guessed.
- Replicates are aggregated explicitly and never counted as independent
  proteins.
- All learned preprocessing is fit **inside** training folds.
- Identical sequences / sequence clusters / publications never straddle
  forbidden split boundaries. Random splits are diagnostic-only and cannot
  become champion models.
- The locked test set is never used for fitting or model selection.
- Every run is retained — including failures. Champions are superseded by
  archiving, never deletion.
- A prediction is a computational estimate, not experimental evidence.
  Responses say so explicitly.

## Installation

```bash
uv sync --extra dev --extra protein --extra prediction        # core Phase 3 (+ ESM-2)
uv sync --extra dev --extra prediction --extra modeling       # + CatBoost/XGBoost (optional)
```

Core install stays light: `prediction` extra = scikit-learn + matplotlib;
`modeling` extra (CatBoost/XGBoost) is optional and its models are skipped
with a recorded reason when absent.

## Key modules

| Module | Role |
|---|---|
| `enzyme_x.prediction.targets` | target registry + endpoint mapping |
| `enzyme_x.prediction.data` | audit, units, conditions, dataset builder, PAZy download |
| `enzyme_x.prediction.features` | feature groups A–H + matrix assembly |
| `enzyme_x.prediction.splits` | sequence clustering + leakage-safe strategies |
| `enzyme_x.prediction.models` | regressor catalog, fold-safe pipelines, CV loop |
| `enzyme_x.prediction.evaluation` | metrics, per-group metrics, residual plots |
| `enzyme_x.prediction.uncertainty` | conformal intervals + ensemble spread |
| `enzyme_x.prediction.domain` | applicability-domain (OOD) assessment |
| `enzyme_x.prediction.service` | orchestration: train → register → champion → predict |

Database tables live in `enzyme_x.database.prediction_models`
(`prediction_targets`, `prediction_datasets`, `dataset_observations`,
`training_runs`, `registered_models`, `prediction_logs`); migration
`… → 3ec3d483934f`. Large artifacts live under `derived/prediction/`.
