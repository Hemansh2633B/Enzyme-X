# Active-Learning Validation (Sprint 6)

Validation methodology for acquisition claims in Enzyme-X:

1. **Isolation**: acquisition sees label-free views only; proven by
   test (scrambled hidden labels ⇒ identical first batch). Train-side
   statistics (normalisation, best-observed for EI) derive from
   revealed rows only.
2. **Independent evaluation**: component-disjoint (sequence cluster ∪
   publication) evaluation partition, never queried, never tuned on.
3. **Baseline discipline**: random sampling on identical budgets/seeds;
   deltas reported with between-seed std. A delta within noise is
   reported as noise.
4. **Estimability**: below 12 proteins / 20 observations / 3 components
   the verdict is `inconclusive` — requirements are never relaxed to
   manufacture a learning curve.

## Current evidence status

- **Synthetic fixture (plumbing)**: 9 strategies × 3 seeds ran end-to-end
  (27 persisted evaluations); all ≈ random within seed variance — the
  machinery is validated, no strategy ranking is claimed.
- **Real data**: corpus still empty (Sprint 1 gates); retrospective
  benchmark on real eligible data is **not yet demonstrated**.
- Chronological retrospective evaluation is designed (partition by
  publication year) but requires multi-year eligible data — future work.
