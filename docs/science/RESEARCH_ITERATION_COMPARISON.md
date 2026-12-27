# Research Iteration Comparison (Sprint 6)

Comparing iterations answers "what changed?" — and refuses to confuse
causes. `research/comparison.py` tracks, per pair: indicator deltas
(after-values + within-iteration change), knowledge-gap transitions
(newly resolved/opened), acquisition runs between iterations, and
scorecards.

Every comparison carries **confound flags**:

- dataset identity differs between iterations → deltas may reflect a
  new dataset, not better research;
- iterations from different sessions/objectives → not a progression.

A confounded comparison is still useful (it sizes the dataset effect),
but it must never be quoted as improvement. This mirrors the Sprint 5
experiment-comparison rule (champion promotion requires protocol
equivalence) at the research-programme level. Persisted comparisons
(`research_comparisons`) are shown in the dashboard with their
confounded status visible.
