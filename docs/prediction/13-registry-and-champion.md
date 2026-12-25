# Registry & champion — history is append-only

## Training runs (`training_runs`)

Every executed train call writes one row per (config × model): status
(`completed|failed`), full hyperparameters, OOF + per-group + residual
metrics, CV fold summary, split summary (incl. locked-test metadata),
conformal summary, artifact path + SHA-256 of the pickled final pipeline.
Run artifacts live in `derived/prediction/runs/<target>/<run_key[:16]>/`
(`model.pkl`, `oof_predictions.json.gz`, `manifest.json`, plots). The
`run_key` is a content hash over dataset checksum, model, config,
strategy, transform, seed, library versions and a repeat counter — so
re-running the identical experiment is visibly a *new* run, and its
identity is still deterministic given registry history.

Failed runs are retained with their error. Deleting poor results would
make every later "best model" claim unfalsifiable.

## Registered models (`registered_models`)

A completed, leakage-safe run can be registered as a candidate
(`register_model_from_run`); random-split runs are refused. Registration
copies the run manifest (columns, conformal half-width, domain reference,
library versions, dataset identity) into the model row and links the same
artifact (single source of bytes, checksum-verified).

## Champion selection

```bash
enzyme-x prediction models champion --target tpa_release --metric rmse
```

`select_champion` considers completed non-random runs for the target and
picks the best by the chosen OOF metric (`rmse|mae|median_absolute_error`
lower-better; `r2|spearman` higher-better). The locked test set is never
consulted (`selection.locked_test_used = False`). The winner is registered
(version bumps per target) and promoted; the previous champion's status
becomes `archived` — retained, inspectable, and re-promotable via
`prediction models promote <model-id>` (which archives the incumbent in
turn). Exactly one `champion` per target at any time.

## Refinement without overwriting

To refine: train again with a narrower `--models/--configs` selection
and/or a different `--seed`, `--strategy` or `--transform`. New runs pile
up beside old ones; promote only when OOF evidence under the *same*
methodology justifies it. There is deliberately **no retrain-on-champion
automation** and no feedback from served predictions into training
(`prediction_logs` are an audit trail, explicitly never labels).

## Caveat

Pickled pipelines are loaded for serving (`pickle.load` in
`PredictionService.predict`). Only load artifacts from your own registry —
the same trust boundary as any `.pkl` model file.
