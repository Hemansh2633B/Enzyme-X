# Multi-Task Learning (Sprint 5A, §17D)

## Scientific position

PET mass loss, TPA release and MHET release are distinct endpoints
(different quantities; mass loss is a fraction/percent while releases
are molar rates) measured under different eligibility rules. Enzyme-X
therefore never merges their values, never trains one regressor on a
pooled target, and never reports a cross-target composite score.

## What is implemented

`MultiTaskHeads` (`prediction/models/multitask.py`): one independent
catalogue head per endpoint over a **shared frozen representation**
(the same assembled feature matrix). Each head:

- trains only on rows where its endpoint was actually observed
  (missing labels excluded per head — never imputed as 0 or negative);
- requires ≥3 observed labels, else records `insufficient_data` and
  fits nothing;
- predicts in its own canonical unit, reported per target.

Sharing is representation-level only: no parameter sharing, no imposed
correlations, no causal assumptions between endpoints. Whether joint
modelling helps at all is an empirical question per target pair —
answerable only with eligible multi-endpoint data, which does not yet
exist in this deployment.

## Catalogue integration

`multi_task_heads` appears in the catalogue for discoverability; it is a
container, not a single-target estimator, and `benchmark_models` skips
it with that reason (per-endpoint evaluation goes through the container
+ existing grouped CV per head).

## Promotion rule

A multi-task model may only be championed per-endpoint, on that
endpoint's grouped evaluation. Averaged multi-target scores do not
exist in this codebase by design.
