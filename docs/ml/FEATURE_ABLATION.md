# Feature Ablation (ML view)

The executable harness and its current honest output live in
`docs/science/FEATURE_ABLATION.md` and `docs/science/REPRESENTATION_BENCHMARKS.md`
(single source of truth — not duplicated here).

Sprint 5 additions on top of the Sprint 2/3 harness:

- the 13 registered `cfg_*` fusion configurations
  (`docs/ml/MULTIMODAL_FEATURE_FUSION.md`) give ablations stable,
  citable identities tied to dataset manifests;
- `enzyme-x prediction ablation --target X` exposes the harness via CLI;
- `enzyme-x prediction benchmark --target X` adds same-protocol
  model-family comparison (all catalogue models, identical grouped
  splits, per-model OOF metrics with n);
- every metric carries its sample count; synthetic datasets are flagged
  `is_synthetic` in all outputs.

Current status remains: all targets `not_eligible` on the real corpus
(Sprint 1 gates intact); ablation machinery verified on synthetic
plumbing data only.
