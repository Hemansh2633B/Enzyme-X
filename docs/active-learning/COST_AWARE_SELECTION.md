# Cost-Aware Selection (Sprint 6B/F, §5F, §24)

Relative computational cost units (`acquisition/strategies.py:COST_UNITS`)
order the *next computational step* for a candidate from availability
facts only (has embedding? has structure? prediction exists?):

```text
evidence/structure retrieval 1 · embedding reuse 2 · lightweight
inference 5 · structural features 8 · embedding generation 20 ·
structure prediction 50
```

- `candidate_cost(candidate)` returns breakdown, cheapest next step,
  and flags (`needs_structure_prediction`, …); stored in components.
- `cost_aware` strategy ranks by `informativeness / (1 + cost)` — a
  50×-more-expensive candidate must be ~50× more informative to win.
- §24 tier ordering (`research/cycle.prioritise_computation`):
  evidence retrieval < structure/embedding retrieval < cached-embedding
  reuse < lightweight inference < independent model comparison <
  structure prediction < additional structural investigation.
- Estimated costs (units) are recorded separately from *measured*
  costs (HPC job runtimes / iteration consumption). Neither is
  presented as money; both are auditable planning signals.

The expensive-step trap is structural: a candidate needing de novo
structure prediction cannot outrank an equally informative cached one
unless its information gain actually justifies the spend.
