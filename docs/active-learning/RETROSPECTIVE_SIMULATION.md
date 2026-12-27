# Retrospective Simulation (Sprint 6C, §8–10)

`active_learning/simulator.py` (v2) replaces the Phase 6 remainder-eval
design with a strict protocol:

1. **Component-disjoint partition** (union-find over shared sequence
   cluster OR publication): labelled initial pool / hidden query pool /
   independent **evaluation set**.
2. **Hidden-label isolation**: acquisition receives only `CandidateView`
   objects (protein id, k-mers, cluster, publication ids, observation
   *count*, availability flags) plus signals derived from revealed
   training rows. Labels live in `HiddenLabelStore`; they enter
   training only for selected proteins. `select_batch`'s signature
   cannot see labels even in principle.
3. **Isolation proof (tested)**: scrambling every hidden query-pool
   label leaves the first acquisition batch byte-identical for a fixed
   seed; later rounds may differ only because revealed labels entered
   training.
4. **Evaluation**: metrics (MAE/RMSE/Spearman) computed on the untouched
   evaluation set each round; RandomForest refit per round.
5. **Estimability**: ≥12 proteins, ≥20 observations, ≥3 independent
   components required, else `inconclusive` with reasons. On the real
   corpus (empty) the benchmark is `inconclusive` — by design.

Strategies compared under identical budgets/seeds: random (baseline),
uncertainty, diversity, committee, knowledge_gap, expected_improvement,
cost_aware, combined, pareto. Results persist to
`acquisition_evaluations` (one row per strategy×seed, evidence class
`simulation`) via `active-learning benchmark` / `POST /active-learning/benchmarks`.

The legacy `simulation.run_simulation` remains for backward compatibility
(remainder-evaluation); new claims must use v2.
