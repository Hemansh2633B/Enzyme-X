# Advanced Acquisition (Sprint 6B, §5)

Production scoring (`acquisition/functions.py:score_candidates`) attaches
transparent, separately-inspectable components to every candidate;
Sprint 6 adds EI, cost, gap-v2 and a family-collapsed committee on top
of the Phase 6 signals (uncertainty, disagreement, novelty, scarcity,
gap relevance). Out-of-domain candidates still get their uncertainty
component discounted — unreliable extrapolation is never rewarded.

| Strategy | Signal | Guardrail |
|---|---|---|
| `uncertainty` | conformal interval width | OOD discounted; width ≠ value |
| `committee` | std across **model families** | same-family configs collapse to one voice (`committee_spread`) |
| `expected_improvement` | Gaussian EI vs best *experimental* value | per-endpoint only; endpoints never pooled; sigma=0 ⇒ EI=0 |
| `cost_aware` | informativeness/(1+cost units) | expensive steps must earn their cost (§24) |
| `knowledge_gap`/`gap_driven` | gap refs + v2 signals | scarcity, conflict, missing structure/conditions, no experiments |
| `diversity`/`cluster` | k-mer novelty / scarce clusters | MMR-style greedy; cluster caps available |
| `pareto` | non-dominated fronts | trade-offs stay visible (MULTI_OBJECTIVE_SELECTION.md) |
| `combined` | legacy weighted sum | documented weights; components always shown |
| `random` | seeded shuffle | the mandatory baseline |

## Expected improvement details

`expected_improvement(mu, sigma, best_observed, maximize)` uses the
closed-form Gaussian EI. In production scoring, sigma is the conformal
half-width when no posterior exists (stated in code), and
`best_observed` comes from unit-converted experimental measurements
only (`best_observed_for_target`) — never from predictions. EI is
computed per target; PET mass loss / TPA / MHET are never combined
into a composite objective.

## Explainability

`enzyme-x active-learning explain <run_id> [protein_id]` prints the
persisted components (EI + reference, cost breakdown, committee
families, gap signals) for any candidate. Dashboard candidate cards
show cost units and committee families under the rationale.
