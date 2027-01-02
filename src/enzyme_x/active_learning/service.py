"""Active-learning service: pool -> score -> rank -> persist -> review (§12)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.active_learning.acquisition.functions import (
    measured_kmers_for,
    rank_candidates,
    score_candidates,
)
from enzyme_x.active_learning.candidates import build_candidate_pool
from enzyme_x.core.enums import RecommendationReviewAction
from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.intelligence_models import (
    AcquisitionRun,
    ActiveLearningCandidate,
    ActiveLearningReview,
)
from enzyme_x.database.repositories import IntelligenceRepository


def _checksum(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def recommend(
    session: Session,
    settings: Any,
    *,
    target_key: str | None = None,
    strategy: str = "combined",
    batch_size: int = 10,
    weights: dict[str, float] | None = None,
    diversity_penalty: float = 0.15,
    similarity_threshold: float = 0.7,
    substrate_abbreviation: str | None = None,
    enzyme_family: str | None = None,
    use_predictions: bool = True,
    actor: str = "active_learning",
    max_per_cluster: int | None = None,
    cost_budget: float | None = None,
    seed: int = 42,
    auto_simulate: bool = True,
    execute_simulations: bool | None = None,
    simulation_engine: str | None = None,
    simulation_num_samples: int | None = None,
    simulation_dry_run: bool = False,
    simulation_max_candidates: int | None = None,
    simulation_max_estimated_seconds: float | None = None,
    simulation_max_cost_units: float | None = None,
    simulation_service: Any | None = None,
    # Short aliases for direct library callers; the simulation_* names are
    # canonical on REST/CLI and in persisted acquisition configs.
    dry_run: bool | None = None,
    max_candidates: int | None = None,
    max_estimated_seconds: float | None = None,
    max_cost_units: float | None = None,
) -> AcquisitionRun:
    if dry_run is not None:
        simulation_dry_run = dry_run
    if max_candidates is not None:
        simulation_max_candidates = max_candidates
    if max_estimated_seconds is not None:
        simulation_max_estimated_seconds = max_estimated_seconds
    if max_cost_units is not None:
        simulation_max_cost_units = max_cost_units
    pool = build_candidate_pool(
        session,
        target_key=target_key,
        substrate_abbreviation=substrate_abbreviation,
        enzyme_family=enzyme_family,
        similarity_threshold=similarity_threshold,
    )
    measured = measured_kmers_for(session, target_key=target_key)
    scored = score_candidates(
        session,
        settings,
        pool,
        target_key=target_key,
        measured_kmers=measured,
        weights=weights,
        use_predictions=use_predictions,
    )
    selected = rank_candidates(
        scored,
        strategy=strategy,
        batch_size=batch_size,
        diversity_penalty=diversity_penalty,
        max_per_cluster=max_per_cluster,
        cost_budget=cost_budget,
        seed=seed,
    )
    selected_ids = {c["protein_id"] for c in selected}
    engine_name = simulation_engine or str(
        getattr(settings, "simulation_engine", "bioemu") or "bioemu"
    )
    samples = (
        int(getattr(settings, "simulation_num_samples", 1))
        if simulation_num_samples is None
        else simulation_num_samples
    )
    max_candidates = (
        simulation_max_candidates
        if simulation_max_candidates is not None
        else int(getattr(settings, "simulation_max_candidates", 100))
    )
    max_estimated_seconds = (
        simulation_max_estimated_seconds
        if simulation_max_estimated_seconds is not None
        else float(getattr(settings, "simulation_max_estimated_seconds", 3600.0))
    )
    max_cost_units = (
        simulation_max_cost_units
        if simulation_max_cost_units is not None
        else float(getattr(settings, "simulation_max_cost_units", 1000.0))
    )
    config = {
        "target_key": target_key,
        "strategy": strategy,
        "batch_size": batch_size,
        "weights": weights or {},
        "diversity_penalty": diversity_penalty,
        "similarity_threshold": similarity_threshold,
        "substrate_abbreviation": substrate_abbreviation,
        "enzyme_family": enzyme_family,
        "use_predictions": use_predictions,
        "max_per_cluster": max_per_cluster,
        "cost_budget": cost_budget,
        "seed": seed,
        "auto_simulate": auto_simulate,
        "simulation_governance": {
            "execute": execute_simulations,
            "default_auto_execute": bool(getattr(settings, "simulation_auto_execute", False)),
            "dry_run": simulation_dry_run,
            "engine": engine_name,
            "num_samples": samples,
            "max_candidates": max_candidates,
            "max_estimated_seconds": max_estimated_seconds,
            "max_cost_units": max_cost_units,
            "estimate_basis": "configuration_heuristic_not_measured",
        },
    }
    pool_checksum = _checksum([c["protein_id"] for c in scored])
    run = AcquisitionRun(
        target_key=target_key or "any",
        strategy=strategy,
        config=config,
        pool_checksum=pool_checksum,
        candidate_count=len(scored),
        selected_count=len(selected),
        summary={
            "actor": actor,
            "with_prediction": sum(1 for c in scored if c.get("_prediction") is not None),
            "out_of_domain": sum(1 for c in scored if c.get("_out_of_domain")),
            "selected_cost_units": round(
                sum(float((c.get("components") or {}).get("cost_units") or 0.0) for c in selected),
                3,
            ),
            "selected_clusters": len({c.get("cluster_id") for c in selected}),
            "note": (
                "Acquisition scores prioritise informative measurements; "
                "they are not activity predictions."
            ),
        },
    )
    session.add(run)
    session.flush()
    rank_order = {c["protein_id"]: i + 1 for i, c in enumerate(selected)}
    # Unselected candidates keep their pool order after the selected batch.
    next_rank = len(selected) + 1
    for candidate in scored:
        pid = candidate["protein_id"]
        is_selected = pid in selected_ids
        rank = rank_order.get(pid, next_rank)
        if not is_selected:
            next_rank += 1
        rationale_bits = [
            f"reasons={','.join(candidate.get('reasons') or [])}",
            f"experiments={candidate.get('experiment_count', 0)}",
            f"cluster={candidate.get('cluster_id')} (size {candidate.get('cluster_size')})",
        ]
        # Persist the optimization/acquisition result alongside its components;
        # it is needed by the default computational follow-through even when
        # no champion prediction is available.
        comps = dict(candidate.get("components") or {})
        comps["combined_score"] = candidate.get("combined_score")
        rationale_bits.append(
            "components: "
            + ", ".join(f"{k}={v}" for k, v in comps.items() if isinstance(v, (float, int)))
        )
        if candidate.get("_out_of_domain"):
            rationale_bits.append("out-of-domain: uncertainty discounted (limited model support)")
        session.add(
            ActiveLearningCandidate(
                run_id=run.id,
                protein_id=pid,
                target_key=target_key,
                rank=rank,
                selected=is_selected,
                prediction=candidate.get("_prediction"),
                prediction_unit=candidate.get("_prediction_unit"),
                uncertainty=(candidate.get("components") or {}).get("uncertainty_raw"),
                domain_status=candidate.get("_domain_status"),
                components=comps,
                rationale="; ".join(rationale_bits),
                evidence_status=(
                    "experimentally_uncharacterized"
                    if candidate.get("experiment_count", 0) == 0
                    else "partially_characterized"
                ),
                graph_context={
                    "accession": candidate.get("accession"),
                    "family": candidate.get("family"),
                    "embedding_models": candidate.get("embedding_models"),
                    "structure_count": candidate.get("structure_count"),
                    "gap_refs": candidate.get("gap_refs"),
                    "candidate_context": candidate.get("candidate_context"),
                    "cluster_id": candidate.get("cluster_id"),
                },
            )
        )
    run.result_checksum = _checksum([c["protein_id"] for c in selected])
    session.commit()
    session.refresh(run)

    if auto_simulate:
        # Batch size controls only the acquisition shortlist.  Computational
        # follow-through considers the complete scored pool, subject to explicit
        # hard caps.  The default is deferred; explicit queue/execute modes remain.
        from enzyme_x.active_learning.computation import submit_candidate_simulations

        persisted_candidates = list(
            session.query(ActiveLearningCandidate)
            .filter(ActiveLearningCandidate.run_id == run.id)
            .order_by(ActiveLearningCandidate.rank, ActiveLearningCandidate.id)
            .all()
        )
        outcomes = submit_candidate_simulations(
            session,
            persisted_candidates,
            settings=settings,
            service=simulation_service,
            execute=execute_simulations,
            engine=engine_name,
            num_samples=samples,
            dry_run=simulation_dry_run,
            max_candidates=max_candidates,
            max_estimated_seconds=max_estimated_seconds,
            max_cost_units=max_cost_units,
        )
        outcomes_by_id = {outcome["candidate_id"]: outcome for outcome in outcomes}
        for stored_candidate in persisted_candidates:
            context = dict(stored_candidate.graph_context or {})
            context["candidate_computation"] = outcomes_by_id.get(stored_candidate.id)
            stored_candidate.graph_context = context
        run.summary = {**run.summary, "candidate_computation": outcomes}
        session.commit()
        session.refresh(run)
    return run


def review_candidate(
    session: Session, candidate_id: str, *, action: str, reviewer: str, note: str = ""
) -> ActiveLearningReview:
    if action not in {a.value for a in RecommendationReviewAction}:
        raise DataValidationError("Unsupported review action.", {"action": action})
    candidate = IntelligenceRepository(session).get_candidate(candidate_id)
    if candidate is None:
        raise NotFoundError("active_learning_candidate", candidate_id)
    review = ActiveLearningReview(
        candidate_id=candidate_id, action=action, reviewer=reviewer, note=note
    )
    session.add(review)
    candidate.review_status = action
    session.commit()
    session.refresh(review)
    return review


def run_summary(session: Session, run_id: str) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    run = repo.get_run(run_id)
    if run is None:
        raise NotFoundError("acquisition_run", run_id)
    candidates = repo.candidates_for_run(run_id, limit=1000)
    return {
        "run_id": run.id,
        "target_key": run.target_key,
        "strategy": run.strategy,
        "candidate_count": run.candidate_count,
        "selected_count": run.selected_count,
        "pool_checksum": run.pool_checksum,
        "result_checksum": run.result_checksum,
        "config": run.config,
        "summary": run.summary,
        "candidate_computation": run.summary.get("candidate_computation", []),
        "candidates": [
            {
                "id": c.id,
                "protein_id": c.protein_id,
                "rank": c.rank,
                "selected": bool(c.selected),
                "prediction": c.prediction,
                "uncertainty": c.uncertainty,
                "domain_status": c.domain_status,
                "components": c.components,
                "rationale": c.rationale,
                "evidence_status": c.evidence_status,
                "review_status": c.review_status,
                "graph_context": c.graph_context,
                "computation": (c.graph_context or {}).get("candidate_computation"),
            }
            for c in candidates
        ],
    }
