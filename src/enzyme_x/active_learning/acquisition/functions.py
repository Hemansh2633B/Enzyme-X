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


_MODEL_FAMILY = {
    "ridge": "linear",
    "elastic_net": "linear",
    "huber": "linear",
    "bayesian_ridge": "linear",
    "kernel_ridge": "kernel",
    "svr": "kernel",
    "gaussian_process": "kernel",
    "gaussian_process_matern": "kernel",
    "random_forest": "tree",
    "extra_trees": "tree",
    "hist_gradient_boosting": "tree",
    "catboost": "tree",
    "xgboost": "tree",
    "mlp_regressor": "neural",
    "voting_ensemble": "ensemble",
    "stacking_ensemble": "ensemble",
    "blending_ensemble": "ensemble",
}


def model_family(model_key: str | None) -> str:
    """Documented family tag for committee independence accounting."""
    return _MODEL_FAMILY.get(str(model_key or ""), str(model_key or "unknown"))


def best_observed_for_target(session: Session, target_key: str) -> float | None:
    """Best *experimental* value for the endpoint, unit-converted.

    Only measurements convertible to the target's canonical unit count;
    this is the EI reference (never a prediction).
    """
    from enzyme_x.database.models import Experiment
    from enzyme_x.prediction.data.units import convert as unit_convert
    from enzyme_x.prediction.targets.registry import get_target, map_endpoint

    target = get_target(target_key)
    if target is None:
        return None
    best: float | None = None
    for exp in session.query(Experiment).all():
        if exp.value is None:
            continue
        mapped, _unit = map_endpoint(exp.endpoint, material_category=exp.material_category)
        if mapped is None or mapped.id != target_key:
            continue
        conv = unit_convert(
            float(exp.value),
            exp.unit,
            expected_dimension=target.dimension,
            expected_canonical_unit=target.canonical_unit,
        )
        if conv.ok and conv.normalized_value is not None:
            best = (
                float(conv.normalized_value)
                if best is None
                else max(best, float(conv.normalized_value))
            )
    return best


def committee_disagreement_v2(
    session: Session,
    settings: Any,
    candidates: list[dict[str, Any]],
    *,
    target_key: str,
    max_models: int = 8,
    max_candidates: int = 100,
) -> dict[str, dict[str, Any]]:
    """Family-collapsed committee disagreement (§5C).

    Configurations of one family vote once (their mean). Returns per
    protein {disagreement, families, family_means} so independence (or
    its absence) is auditable in the persisted components.
    """
    from enzyme_x.active_learning.acquisition.strategies import committee_spread

    repo = PredictionRepository(session)
    models = repo.list_models(target_key=target_key, status="candidate", limit=max_models)
    champion = repo.champion_for(target_key)
    rows = ([champion] if champion else []) + list(models)
    rows = [m for m in rows if m is not None][: max_models + 1]
    if len(rows) < 2:
        return {}
    from enzyme_x.prediction.service import PredictionService

    service = PredictionService(session, settings=settings)
    out: dict[str, dict[str, Any]] = {}
    for candidate in candidates[:max_candidates]:
        by_family: dict[str, list[float]] = {}
        for model in rows:
            try:
                result = service.predict(protein_id=candidate["protein_id"], model_id=model.id)
                by_family.setdefault(model_family(getattr(model, "model_key", None)), []).append(
                    float(result["prediction"])
                )
            except Exception:  # noqa: BLE001 - best-effort committee member
                continue
        spread = committee_spread(by_family)
        if spread["disagreement"] is not None:
            out[candidate["protein_id"]] = spread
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
    committee_v2: dict[str, dict[str, Any]] = {}
    disagreement: dict[str, float] = {}
    if use_predictions and target_key:
        committee_v2 = committee_disagreement_v2(
            session, settings, candidates, target_key=target_key
        )
        disagreement = {
            pid: float(v["disagreement"])
            for pid, v in committee_v2.items()
            if v.get("disagreement") is not None
        }
    best_observed = (
        best_observed_for_target(session, target_key) if (use_predictions and target_key) else None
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

    # Sprint 6 additions: per-candidate cost, EI (per-endpoint), gap v2.
    from enzyme_x.active_learning.acquisition.strategies import (
        candidate_cost,
        expected_improvement,
        gap_components_v2,
    )

    raw_ei: dict[str, float | None] = {}
    cost_by_pid: dict[str, dict[str, Any]] = {}
    gap2_by_pid: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        pid = candidate["protein_id"]
        cost_by_pid[pid] = candidate_cost(candidate)
        gap2_by_pid[pid] = gap_components_v2(candidate)
        pred = candidate.get("_prediction")
        unc_raw = raw_unc.get(pid)
        if pred is not None and unc_raw is not None and best_observed is not None:
            # All registered Enzyme-X endpoints are degradation yields:
            # higher is more — EI maximises within the single endpoint.
            raw_ei[pid] = expected_improvement(
                float(pred),
                float(unc_raw) / 2.0,  # interval half-width as sigma proxy when no posterior exists
                best_observed=float(best_observed),
                maximize=True,
            )
        else:
            raw_ei[pid] = None

    norm_unc = _normalise(raw_unc)
    norm_dis = _normalise(raw_dis)
    norm_nov = _normalise(raw_nov)
    norm_scar = _normalise(raw_scar)
    norm_gap = _normalise(raw_gap)
    norm_ei = _normalise(raw_ei)
    norm_gap2 = _normalise({pid: gap2_by_pid[pid]["gap_relevance_v2"] for pid in gap2_by_pid})
    total_weight = sum(weights.values()) or 1.0
    for candidate in candidates:
        pid = candidate["protein_id"]
        components = {
            "uncertainty_raw": raw_unc[pid],
            "uncertainty": norm_unc[pid],
            "disagreement_raw": raw_dis[pid],
            "disagreement": norm_dis[pid],
            "committee_families": (committee_v2.get(pid) or {}).get("families"),
            "novelty_raw": raw_nov[pid],
            "novelty": norm_nov[pid],
            "scarcity": norm_scar[pid],
            "gap_relevance": norm_gap[pid],
            "gap_relevance_v2": norm_gap2[pid],
            "gap_signals": gap2_by_pid[pid]["gap_signals"],
            "expected_improvement_raw": raw_ei[pid],
            "expected_improvement": norm_ei[pid],
            "ei_reference": (
                {"best_observed_experimental": best_observed, "maximize": True}
                if best_observed is not None
                else None
            ),
            "cost": cost_by_pid[pid],
            "cost_units": cost_by_pid[pid]["total_cost_units"],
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


class _BatchConstraints:
    """§7 batch constraints: per-cluster caps + total cost budget.

    Applies uniformly across strategies so no strategy can silently
    return a near-duplicate batch or blow a compute budget.
    """

    def __init__(self, max_per_cluster: int | None, cost_budget: float | None) -> None:
        self.max_per_cluster = max_per_cluster
        self.cost_budget = cost_budget
        self.cluster_counts: dict[Any, int] = {}
        self.spent = 0.0

    def cost_of(self, candidate: dict[str, Any]) -> float:
        comps = candidate.get("components") or {}
        return float(comps.get("cost_units") or 0.0)

    def allows(self, candidate: dict[str, Any]) -> bool:
        if self.max_per_cluster is not None:
            cluster = candidate.get("cluster_id")
            if cluster is not None and self.cluster_counts.get(cluster, 0) >= self.max_per_cluster:
                return False
        return not (
            self.cost_budget is not None and self.spent + self.cost_of(candidate) > self.cost_budget
        )

    def take(self, candidate: dict[str, Any]) -> None:
        cluster = candidate.get("cluster_id")
        if cluster is not None:
            self.cluster_counts[cluster] = self.cluster_counts.get(cluster, 0) + 1
        self.spent += self.cost_of(candidate)


def rank_candidates(
    candidates: list[dict[str, Any]],
    *,
    strategy: str,
    batch_size: int,
    diversity_penalty: float = 0.15,
    max_per_cluster: int | None = None,
    cost_budget: float | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a reproducible batch under the named strategy (greedy, deterministic).

    Identical inputs (including seed) reproduce identical selections —
    asserted in tests. Constraints are enforced during selection, and
    the batch may legitimately be smaller than batch_size when caps bind.
    """
    if batch_size < 1:
        return []
    constraints = _BatchConstraints(max_per_cluster, cost_budget)
    ordered = list(candidates)
    strat = (
        AcquisitionStrategy(strategy)
        if strategy in {s.value for s in AcquisitionStrategy}
        else AcquisitionStrategy.COMBINED
    )

    def primary(candidate: dict[str, Any]) -> float:
        comps = candidate.get("components") or {}
        if strat == AcquisitionStrategy.EXPECTED_IMPROVEMENT:
            return -(comps.get("expected_improvement") or 0.0)
        if strat == AcquisitionStrategy.COST_AWARE:
            from enzyme_x.active_learning.acquisition.strategies import cost_aware_score

            return -cost_aware_score(
                float(candidate.get("combined_score") or 0.0),
                float(comps.get("cost_units") or 0.0),
            )
        if strat == AcquisitionStrategy.RANDOM:
            import hashlib as _hashlib

            digest = _hashlib.sha256(f"{seed}:{candidate['protein_id']}".encode()).hexdigest()
            return int(digest[:12], 16)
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
            if not constraints.allows(cand):
                continue
            constraints.take(cand)
            cand["pareto_rank"] = ranks.get(pid)
            out.append(cand)
        # If constraints rejected some Pareto picks, top up front-by-front.
        if len(out) < batch_size:
            chosen = {c["protein_id"] for c in out}
            for layer_rank, pid in enumerate(selected_ids):
                _ = layer_rank
                cand = by_id[pid]
                if pid in chosen or not constraints.allows(cand):
                    continue
                constraints.take(cand)
                cand["pareto_rank"] = ranks.get(pid)
                out.append(cand)
                if len(out) >= batch_size:
                    break
        return out[:batch_size]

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
                if not constraints.allows(candidate):
                    continue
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
            if best is None:
                break  # constraints exhausted the feasible pool
            constraints.take(best)
            selected.append(best)
            remaining.remove(best)
        return selected

    ordered.sort(key=lambda c: (primary(c), c["protein_id"]))
    picked: list[dict[str, Any]] = []
    for cand in ordered:
        if len(picked) >= batch_size:
            break
        if not constraints.allows(cand):
            continue
        constraints.take(cand)
        picked.append(cand)
    return picked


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
