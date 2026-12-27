"""Acquisition functions & strategies (Phase 6 §11).

Every candidate carries transparent per-criterion components; the combined
strategy is a documented weighted sum of normalised components (weights in
config). High uncertainty is *informativeness*, never predicted activity.
Domain distance flags limited model support, not poor enzymes.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.active_learning.candidates import sequence_distance
from enzyme_x.core.enums import AcquisitionStrategy
from enzyme_x.database.models import Protein
from enzyme_x.database.repositories import PredictionRepository

DEFAULT_WEIGHTS = {
    "uncertainty": 0.30,
    "disagreement": 0.15,
    "novelty": 0.20,
    "scarcity": 0.20,
    "gap_relevance": 0.15,
}

_OUT_OF_DOMAIN = {"out_of_domain", "out-of-domain", "outside"}


def champion_predictions(
    session: Session,
    settings: Any,
    candidates: list[dict[str, Any]],
    *,
    target_key: str,
    max_candidates: int = 200,
) -> dict[str, dict[str, Any]]:
    """Champion prediction + interval width + domain per candidate (best effort)."""
    repo = PredictionRepository(session)
    champion = repo.champion_for(target_key)
    if champion is None:
        return {}
    from enzyme_x.prediction.service import PredictionService

    service = PredictionService(session, settings=settings)
    out: dict[str, dict[str, Any]] = {}
    for candidate in candidates[:max_candidates]:
        try:
            result = service.predict(protein_id=candidate["protein_id"], target_key=target_key)
        except Exception:  # noqa: BLE001 - prediction is best-effort context
            continue
        out[candidate["protein_id"]] = result
    return out


def committee_disagreement(
    session: Session,
    settings: Any,
    candidates: list[dict[str, Any]],
    *,
    target_key: str,
    max_models: int = 5,
    max_candidates: int = 100,
) -> dict[str, float]:
    """Std-dev of predictions across candidate+champion models per protein."""
    repo = PredictionRepository(session)
    models = repo.list_models(target_key=target_key, status="candidate", limit=max_models)
    champion = repo.champion_for(target_key)
    model_rows = ([champion] if champion else []) + list(models)
    model_rows = [m for m in model_rows if m is not None][: max_models + 1]
    if len(model_rows) < 2:
        return {}
    from enzyme_x.prediction.service import PredictionService

    service = PredictionService(session, settings=settings)
    out: dict[str, float] = {}
    for candidate in candidates[:max_candidates]:
        values: list[float] = []
        for model in model_rows:
            try:
                result = service.predict(protein_id=candidate["protein_id"], model_id=model.id)
                values.append(float(result["prediction"]))
            except Exception:  # noqa: BLE001
                continue
        if len(values) >= 2:
            mean = sum(values) / len(values)
            out[candidate["protein_id"]] = (
                sum((v - mean) ** 2 for v in values) / len(values)
            ) ** 0.5
    return out


def _normalise(values: dict[str, float | None]) -> dict[str, float]:
    present = {k: v for k, v in values.items() if v is not None}
    if not present:
        return dict.fromkeys(values, 0.0)
    lo = min(present.values())
    hi = max(present.values())
    if hi == lo:
        return {k: (0.5 if v is not None else 0.0) for k, v in values.items()}
    return {k: ((float(v) - lo) / (hi - lo) if v is not None else 0.0) for k, v in values.items()}


def score_candidates(
    session: Session,
    settings: Any,
    candidates: list[dict[str, Any]],
    *,
    target_key: str | None,
    measured_kmers: list[frozenset[str]] | None = None,
    weights: dict[str, float] | None = None,
    use_predictions: bool = True,
) -> list[dict[str, Any]]:
    """Attach transparent components + combined score to each candidate."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    predictions = (
        champion_predictions(session, settings, candidates, target_key=target_key)
        if use_predictions and target_key
        else {}
    )
    disagreement = (
        committee_disagreement(session, settings, candidates, target_key=target_key)
        if use_predictions and target_key
        else {}
    )
    raw_unc: dict[str, float | None] = {}
    raw_dis: dict[str, float | None] = {}
    raw_nov: dict[str, float | None] = {}
    raw_scar: dict[str, float | None] = {}
    raw_gap: dict[str, float | None] = {}
    for candidate in candidates:
        pid = candidate["protein_id"]
        pred = predictions.get(pid)
        if pred:
            lower = pred.get("interval_lower")
            upper = pred.get("interval_upper")
            value = float(pred.get("prediction") or 0.0)
            if lower is not None and upper is not None:
                raw_unc[pid] = float(upper) - float(lower)
            else:
                raw_unc[pid] = None
            candidate["_prediction"] = value
            candidate["_prediction_unit"] = pred.get("unit")
            candidate["_domain_status"] = pred.get("domain_status") or pred.get(
                "applicability_domain"
            )
            domain = str(candidate.get("_domain_status") or "")
            candidate["_out_of_domain"] = (
                domain.lower() in _OUT_OF_DOMAIN or "out" in domain.lower()
            )
        else:
            raw_unc[pid] = None
            candidate["_prediction"] = None
            candidate["_prediction_unit"] = None
            candidate["_domain_status"] = None
            candidate["_out_of_domain"] = False
        raw_dis[pid] = disagreement.get(pid)
        kmers = candidate.get("kmers") or frozenset()
        references = measured_kmers or []
        if kmers and references:
            raw_nov[pid] = min(sequence_distance(kmers, ref) for ref in references)
        elif kmers:
            raw_nov[pid] = 0.5
        else:
            raw_nov[pid] = None
        cluster_size = candidate.get("cluster_size") or 1
        family_exp = candidate.get("family_experiments") or 0
        raw_scar[pid] = 1.0 / (1.0 + cluster_size) + 1.0 / (1.0 + family_exp)
        gap_scores = [
            float(g.get("priority_score") or 0.0) for g in candidate.get("gap_refs") or []
        ]
        raw_gap[pid] = max(gap_scores) if gap_scores else 0.0

    norm_unc = _normalise(raw_unc)
    norm_dis = _normalise(raw_dis)
    norm_nov = _normalise(raw_nov)
    norm_scar = _normalise(raw_scar)
    norm_gap = _normalise(raw_gap)
    total_weight = sum(weights.values()) or 1.0
    for candidate in candidates:
        pid = candidate["protein_id"]
        components = {
            "uncertainty_raw": raw_unc[pid],
            "uncertainty": norm_unc[pid],
            "disagreement_raw": raw_dis[pid],
            "disagreement": norm_dis[pid],
            "novelty_raw": raw_nov[pid],
            "novelty": norm_nov[pid],
            "scarcity": norm_scar[pid],
            "gap_relevance": norm_gap[pid],
            "weights": dict(weights),
            "out_of_domain": bool(candidate.get("_out_of_domain")),
        }
        combined = (
            weights["uncertainty"] * norm_unc[pid]
            + weights["disagreement"] * norm_dis[pid]
            + weights["novelty"] * norm_nov[pid]
            + weights["scarcity"] * norm_scar[pid]
            + weights["gap_relevance"] * norm_gap[pid]
        ) / total_weight
        # Out-of-domain candidates have unreliable predictions: their
        # uncertainty component is not rewarded (documented guard, §11.2).
        if candidate.get("_out_of_domain"):
            combined = (
                weights["disagreement"] * norm_dis[pid]
                + weights["novelty"] * norm_nov[pid]
                + weights["scarcity"] * norm_scar[pid]
                + weights["gap_relevance"] * norm_gap[pid]
            ) / total_weight
            components["uncertainty_discounted_out_of_domain"] = True
        candidate["components"] = components
        candidate["combined_score"] = combined
    return candidates


def rank_candidates(
    candidates: list[dict[str, Any]],
    *,
    strategy: str,
    batch_size: int,
    diversity_penalty: float = 0.15,
) -> list[dict[str, Any]]:
    """Select a reproducible batch under the named strategy (greedy, deterministic)."""
    if batch_size < 1:
        return []
    ordered = list(candidates)
    strat = (
        AcquisitionStrategy(strategy)
        if strategy in {s.value for s in AcquisitionStrategy}
        else AcquisitionStrategy.COMBINED
    )

    def primary(candidate: dict[str, Any]) -> float:
        comps = candidate.get("components") or {}
        if strat == AcquisitionStrategy.UNCERTAINTY:
            return -(comps.get("uncertainty") or 0.0)
        if strat == AcquisitionStrategy.COMMITTEE:
            return -(comps.get("disagreement") or 0.0)
        if strat == AcquisitionStrategy.GAP_DRIVEN:
            return -(comps.get("gap_relevance") or 0.0)
        if strat == AcquisitionStrategy.DIVERSITY:
            return -(comps.get("novelty") or 0.0)
        if strat == AcquisitionStrategy.CLUSTER:
            # Cluster round-robin is handled by the MMR path below; the sort
            # key only needs a deterministic float (scarcity first).
            return -(comps.get("scarcity") or 0.0)
        return -(candidate.get("combined_score") or 0.0)

    if strat == AcquisitionStrategy.PARETO:
        from enzyme_x.active_learning.acquisition.pareto import select_pareto_batch

        objective_keys = [
            "uncertainty",
            "disagreement",
            "novelty",
            "scarcity",
            "gap_relevance",
        ]
        objectives = {
            c["protein_id"]: {
                k: float((c.get("components") or {}).get(k) or 0.0) for k in objective_keys
            }
            for c in ordered
        }
        selected_ids, details = select_pareto_batch(
            objectives, batch_size=batch_size, keys=objective_keys
        )
        by_id = {c["protein_id"]: c for c in ordered}
        ranks = details.get("front_ranks") or {}
        out = []
        for pid in selected_ids:
            cand = by_id[pid]
            cand["pareto_rank"] = ranks.get(pid)
            out.append(cand)
        return out

    if strat in {
        AcquisitionStrategy.DIVERSITY,
        AcquisitionStrategy.CLUSTER,
        AcquisitionStrategy.COMBINED,
    }:
        # Greedy selection with a diversity penalty against already-selected
        # near-identical proteins (MMR-style, deterministic tie-breaking).
        selected: list[dict[str, Any]] = []
        remaining = list(ordered)
        base_order = sorted(remaining, key=lambda c: (primary(c), c["protein_id"]))
        remaining = base_order
        while remaining and len(selected) < batch_size:
            best: dict[str, Any] | None = None
            best_value: float | None = None
            for candidate in remaining:
                value = _base_value(candidate, strat)
                if selected and strat != AcquisitionStrategy.CLUSTER:
                    kmers = candidate.get("kmers") or frozenset()
                    if kmers:
                        nearest = (
                            min(
                                sequence_distance(kmers, (s.get("kmers") or frozenset()))
                                for s in selected
                                if s.get("kmers")
                            )
                            if any(s.get("kmers") for s in selected)
                            else 1.0
                        )
                        value -= diversity_penalty * (1.0 - nearest)
                if (
                    best_value is None
                    or value > best_value
                    or (
                        value == best_value
                        and best is not None
                        and candidate["protein_id"] < best["protein_id"]
                    )
                ):
                    best = candidate
                    best_value = value
            assert best is not None
            selected.append(best)
            remaining.remove(best)
        return selected

    ordered.sort(key=lambda c: (primary(c), c["protein_id"]))
    return ordered[:batch_size]


def _base_value(candidate: dict[str, Any], strat: AcquisitionStrategy) -> float:
    comps = candidate.get("components") or {}
    if strat == AcquisitionStrategy.DIVERSITY:
        return float(comps.get("novelty") or 0.0)
    if strat == AcquisitionStrategy.CLUSTER:
        # Prefer representatives of small/under-covered clusters first.
        return float(comps.get("scarcity") or 0.0)
    return float(candidate.get("combined_score") or 0.0)


def measured_kmers_for(session: Session, *, target_key: str | None = None) -> list[frozenset[str]]:
    from enzyme_x.active_learning.candidates import kmer_set

    measured_ids: set[str] = set()
    from enzyme_x.database.models import Experiment

    for exp in session.query(Experiment).all():
        if exp.value is not None:
            measured_ids.add(exp.protein_id)
    out: list[frozenset[str]] = []
    for protein in session.query(Protein).all():
        if protein.id in measured_ids and protein.sequence:
            out.append(kmer_set(protein.sequence))
    return out
