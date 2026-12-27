# Controlled Self-Improvement (Sprint 6E, §20–21)

The system may *propose*; humans *dispose*. `propose_self_improvements`
returns advisory proposals only (`auto_apply: False` on every record):

- alternative acquisition strategies to benchmark (cost-aware, EI),
- feature-group / representation comparisons to run,
- new literature sources to try,
- plateau-driven research directions (below).

Forbidden automatically (enforced by construction + tests): promoting
predictions to labels, rewriting observations, deleting unfavourable
results, changing locked-test partitions, relaxing eligibility,
promoting champions without independent validation, overriding human
review. Retraining triggers only on approved dataset-version changes
(governance proposals) or deliberate operator decisions.

## Plateau detection (§21)

`detect_plateau` reads consecutive iteration scorecards/indicators:

- **Metric plateau**: MAE/RMSE relative span < 2% over the last 3
  iterations → diminishing returns signal + directions (underrepresented
  clusters, representation comparison, literature retrieval).
- **Candidate concentration**: identical top candidate sets across
  iterations → selection stuck in existing clusters → rebalance or
  benchmark retrospectively before spending more.

A plateau is a *research-planning* signal. It is never a justification
to modify evaluation data, splits, or eligibility — the detector has
no write path to any of those.
