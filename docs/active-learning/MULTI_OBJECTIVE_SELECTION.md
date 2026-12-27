# Multi-Objective Selection (Sprint 6B, §5G)

Candidates carry named objectives (uncertainty, disagreement, novelty,
scarcity, gap relevance, expected improvement, cost). Two selection
philosophies coexist and both are inspectable:

- **Weighted sum** (`combined`): documented `DEFAULT_WEIGHTS`; weights
  are stored per candidate in `components["weights"]`, and every
  component is shown separately in CLI/dashboard. The sum is a
  convenience, never a hidden oracle.
- **Pareto fronts** (`pareto`): non-dominated sorting over named
  objectives (higher = more desirable; cost enters inverted via its
  own objective when selected). Front rank is recorded per candidate
  (`pareto_rank`); within-front ordering uses a documented
  min-max-normalized proxy with deterministic tie-breaks.

Batch constraints (§7) apply uniformly to all strategies:
`max_per_cluster` (no strategy may flood one sequence cluster) and
`cost_budget` (total relative cost units). When constraints bind, the
batch is legitimately smaller — exclusions are silent no longer: the
selection loop skips infeasible candidates deterministically and the
run summary records selected cost units and distinct clusters.

Researchers can always answer "why this candidate, why not that one"
from persisted components + rationale strings.
