# Learning Curves (Sprint 6C, §10)

Per round, on the independent evaluation set: MAE, RMSE, Spearman,
cumulative acquired observations/proteins, clusters represented and
cluster coverage, publications represented, cumulative cost units,
mean query uncertainty. Per-seed curves persist in
`acquisition_evaluations.curve`; multi-seed aggregation reports
mean ± std per round (between-seed variation is first-class data).

Derived curve statistics (`_learning_curve_stats`):

- **AUC (normalized)**: trapezoid area of MAE vs acquired observations
  divided by span — lower is better; compared against random.
- **Improvement per observation**: total MAE gain / observations acquired.
- **Label efficiency**: interpolated observations needed to reach 90%
  of the initial→final MAE gain (`None` if never reached).

## Measured fixture result (2026-12-27, SYNTHETIC plumbing)

24 synthetic proteins / 48 observations, 6 publications, k-mer features,
seeds 42–44, 3 rounds × batch 2. Final MAE (mean±std across seeds):

| Strategy | Final MAE | AUC | Label-eff(90) |
|---|---|---|---|
| random | 0.217±0.068 | 0.208 | 4.2 |
| uncertainty | 0.205±0.074 | 0.217 | 11.5 |
| diversity | 0.222±0.047 | 0.217 | 11.7 |
| committee | 0.218±0.059 | 0.228 | 10.6 |
| knowledge_gap | 0.211±0.065 | 0.214 | 6.9 |
| expected_improvement | 0.196±0.077 | 0.209 | 7.0 |
| cost_aware | 0.201±0.045 | 0.208 | 6.6 |
| combined | 0.205±0.074 | 0.217 | 11.5 |
| pareto | 0.203±0.056 | 0.221 | 11.7 |

**Honest reading:** on this tiny synthetic fixture every strategy is
within seed noise of random — no improvement is claimed. The fixture
exists to prove the machinery (isolation, curves, persistence), not to
rank strategies. Real-data curves await an eligible corpus.
