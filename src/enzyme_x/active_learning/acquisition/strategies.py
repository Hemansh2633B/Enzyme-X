"""Sprint 6 advanced acquisition mathematics (Phases A/D/E/G).

Pure, label-free functions over candidate component dicts so the same
code paths serve the production recommender and the retrospective
simulator (where labels are hidden — see simulator.HiddenLabelStore).

Scientific guardrails encoded here:

- Expected improvement is per-endpoint only. It takes the endpoint's
  own best-observed value and a direction; endpoints are never pooled
  or combined into a composite objective.
- Cost estimates are *relative computational-cost units* (retrieval <
  cached embedding reuse < light inference < structure prediction),
  used to order work per §24 — not monetary claims.
- Committee disagreement collapses same-family configurations before
  computing spread: three seeds of one forest are one voice, not three
  independent biological evidence sources.
- Out-of-domain uncertainty is discounted upstream (functions.py);
  these helpers never re-reward it.
"""

from __future__ import annotations

import math
from typing import Any


def expected_improvement(
    prediction: float,
    uncertainty: float,
    *,
    best_observed: float,
    maximize: bool,
) -> float:
    """Gaussian expected improvement over the endpoint's best value.

    For maximization (e.g. degradation yield): EI = (mu - f*) Phi(Z) +
    sigma phi(Z), Z = (mu - f*)/sigma. Minimization mirrors the sign.
    Returns 0.0 when sigma <= 0 (no exploration value) — a certain
    prediction below/above the best cannot improve by being measured.
    """
    if uncertainty <= 0:
        return 0.0
    # Work in maximization space regardless of endpoint direction.
    mu = prediction if maximize else -prediction
    best = best_observed if maximize else -best_observed
    diff = mu - best
    z = diff / uncertainty
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return max(0.0, diff * cdf + uncertainty * pdf)


# Relative computational cost units for §24 prioritisation ordering.
# Retrieval/cache reuse is ~free; structure prediction is the expensive
# step that should never be bought when a cheaper analysis answers the
# same question.
COST_UNITS = {
    "evidence_retrieval": 1.0,
    "structure_retrieval": 1.0,
    "embedding_reuse": 2.0,
    "lightweight_inference": 5.0,
    "structural_features": 8.0,
    "structure_prediction": 50.0,
    "embedding_generation": 20.0,
}


def candidate_cost(
    candidate: dict[str, Any],
    *,
    structure_prediction_cost: float = COST_UNITS["structure_prediction"],
) -> dict[str, Any]:
    """Estimate the next computational step cost for one candidate.

    Returns the cheapest sufficient next analysis and its cost, plus a
    breakdown. Uses only *availability facts* (has embedding/structure/
    prediction) — never labels.
    """
    breakdown: dict[str, float] = {}
    if not candidate.get("embedding_models"):
        breakdown["embedding_generation"] = COST_UNITS["embedding_generation"]
    else:
        breakdown["embedding_reuse"] = COST_UNITS["embedding_reuse"]
    if candidate.get("structure_count", 0) and candidate["structure_count"] > 0:
        breakdown["structure_retrieval"] = COST_UNITS["structure_retrieval"]
        breakdown["structural_features"] = COST_UNITS["structural_features"]
    else:
        breakdown["structure_prediction"] = float(structure_prediction_cost)
    if candidate.get("_prediction") is None and candidate.get("embedding_models"):
        breakdown["lightweight_inference"] = COST_UNITS["lightweight_inference"]
    total = round(sum(breakdown.values()), 3)
    cheapest = min(breakdown, key=lambda k: breakdown[k]) if breakdown else "none"
    return {
        "total_cost_units": total,
        "breakdown": breakdown,
        "cheapest_next_step": cheapest,
        "needs_structure_prediction": "structure_prediction" in breakdown,
        "needs_embedding_generation": "embedding_generation" in breakdown,
    }


def cost_aware_score(informativeness: float, cost_units: float) -> float:
    """Information per unit cost with diminishing-cost saturation.

    score = informativeness / (1 + cost) keeps the ranking finite and
    monotone in both inputs; a candidate 50x more expensive must be
    ~50x more informative to win — the documented §24 trade-off.
    """
    if cost_units < 0:
        raise ValueError("cost_units must be non-negative")
    return float(informativeness) / (1.0 + float(cost_units))


def committee_spread(
    predictions_by_family: dict[str, list[float]],
) -> dict[str, Any]:
    """Disagreement across *distinct model families* only.

    ``predictions_by_family`` maps family -> predictions from that
    family's configurations. Each family contributes its mean once;
    spread is the population std across family means. Returns the
    spread plus the participating families so reports can show that
    e.g. three forests counted as one voice.
    """
    family_means = {
        family: sum(values) / len(values)
        for family, values in sorted(predictions_by_family.items())
        if values
    }
    if len(family_means) < 2:
        return {
            "disagreement": None,
            "families": sorted(family_means),
            "family_means": family_means,
        }
    mean = sum(family_means.values()) / len(family_means)
    variance = sum((v - mean) ** 2 for v in family_means.values()) / len(family_means)
    return {
        "disagreement": variance**0.5,
        "families": sorted(family_means),
        "family_means": family_means,
    }


def gap_components_v2(candidate: dict[str, Any]) -> dict[str, Any]:
    """Enriched knowledge-gap relevance from verifiable pool facts.

    Signals (all derived from stored evidence, never invented):
    open-gap priority references, conflicting records, missing
    structure, missing assay conditions, scarce family evidence, and
    no experiments at all. Each is reported separately so researchers
    can inspect *why* a candidate is gap-relevant.
    """
    gap_scores = [float(g.get("priority_score") or 0.0) for g in candidate.get("gap_refs") or []]
    signals = {
        "open_gap_priority": max(gap_scores) if gap_scores else 0.0,
        "conflicting_records": 1.0
        if "conflicting_records" in (candidate.get("reasons") or [])
        else 0.0,
        "missing_structure": 1.0 if not candidate.get("structure_count") else 0.0,
        "missing_embedding": 1.0 if not candidate.get("embedding_models") else 0.0,
        "incomplete_conditions": 1.0
        if "incomplete_conditions" in (candidate.get("reasons") or [])
        else 0.0,
        "no_experiments": 1.0 if not candidate.get("experiment_count") else 0.0,
        "scarce_family_evidence": 1.0 / (1.0 + float(candidate.get("family_experiments") or 0)),
    }
    # Mean of present signals is a documented aggregation; the raw
    # signals travel with the candidate for inspection (no opaque score).
    relevance = sum(signals.values()) / len(signals)
    return {"gap_relevance_v2": relevance, "gap_signals": signals}
