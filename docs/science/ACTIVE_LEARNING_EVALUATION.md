# Active Learning Evaluation

## Existing engine (preserved)

Transparent per-criterion components (uncertainty, committee disagreement,
novelty, cluster scarcity, knowledge-gap relevance), documented weighted
`combined` strategy with an out-of-domain guard (uncertainty not rewarded
where predictions are unreliable), and a retrospective simulation with
true-label reveal on a fixed hidden pool. Below 12 proteins / 20
observations the simulation reports `inconclusive` rather than inventing
a benchmark. Predictions are never substituted for hidden labels;
unlabeled proteins never become negatives.

## Phase 6 additions

- **Pareto acquisition** (`acquisition/pareto.py`): non-dominated fronts
  over named objectives instead of one weighted sum; wired as
  `strategy="pareto"` in candidate ranking and in the simulation
  (uncertainty + novelty-to-revealed-pool objectives). Every selection
  records front ranks for audit display.
- **Committee simulation strategy**: disagreement = std across genuinely
  different families (RandomForest / ExtraTrees / Ridge), compared
  against random, uncertainty, diversity and combined strategies under
  identical seeds/splits.

## Reporting standard

Learning curves (MAE/RMSE vs revealed observations), area under the
learning curve, label efficiency and between-seed variation — reported
only when the historical data are sufficient, and always tied to a
recorded dataset version + seed. No real-data AL result is claimed in
this branch (Phase 2 network blocker); the machinery is unit-tested with
synthetic pools labelled as such.

## Boundary

Acquisition ranks *research informativeness* (uncertainty, novelty,
disagreement). It never asserts that a candidate degrades PET, and any
experimental follow-up design must come from the underlying literature
evidence, not from this ranking.
