"""Progress measurement (Phase 4 §12) — indicators, never a single score.

LLMs never grade their own research. Every number here is computed from
database records and Phase 3 evaluation artifacts; the scorecard reports
each area separately so improvements cannot hide degradations.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import EvidenceClaim, Experiment, Protein, Publication
from enzyme_x.database.repositories import PredictionRepository
from enzyme_x.database.research_models import CandidateClaim


def evidence_indicators(session: Session, session_id: str) -> dict[str, Any]:
    claims = session.query(CandidateClaim).filter(CandidateClaim.session_id == session_id).all()
    experiments = session.query(Experiment).all()
    with_unit = [e for e in experiments if e.unit]
    with_pub = [e for e in experiments if e.publication_id]
    with_conditions = [
        e
        for e in experiments
        if e.temperature_c is not None or e.ph is not None or e.duration_value is not None
    ]
    applied = [c for c in claims if c.applied_experiment_id]
    searches_new = 0
    from enzyme_x.database.research_models import ResearchSearch

    for search in (
        session.query(ResearchSearch).filter(ResearchSearch.session_id == session_id).all()
    ):
        searches_new += int(search.new_count or 0)
    total_exp = len(experiments) or 1
    return {
        "candidate_claims": len(claims),
        "verified_claims": sum(1 for c in claims if c.status == "verified"),
        "rejected_claims": sum(1 for c in claims if c.status == "rejected"),
        "contradictory_claims": sum(1 for c in claims if c.status == "contradictory"),
        "insufficient_claims": sum(1 for c in claims if c.status == "insufficient_information"),
        "pending_review_claims": sum(1 for c in claims if c.review_status == "pending"),
        "applied_experiments": len(applied),
        "new_publications_linked": searches_new,
        "experiments_total": len(experiments),
        "experiments_with_unit_pct": round(100.0 * len(with_unit) / total_exp, 2),
        "experiments_with_publication_pct": round(100.0 * len(with_pub) / total_exp, 2),
        "experiments_with_conditions_pct": round(100.0 * len(with_conditions) / total_exp, 2),
        "proteins_total": session.query(Protein).count(),
        "publications_total": session.query(Publication).count(),
        "evidence_claims_pending": session.query(EvidenceClaim)
        .filter(EvidenceClaim.review_status == "pending")
        .count(),
    }


def dataset_indicators(session: Session) -> dict[str, Any]:
    repo = PredictionRepository(session)
    indicators: dict[str, Any] = {}
    for dataset in repo.list_datasets(limit=100):
        # list is newest-first per target; keep first (latest) per target.
        if dataset.target_key not in indicators:
            indicators[dataset.target_key] = {
                "dataset_id": dataset.id,
                "version": dataset.version,
                "status": dataset.status,
                "observations": dataset.observation_count,
                "proteins": dataset.protein_count,
                "publications": dataset.publication_count,
                "clusters": dataset.cluster_count,
                "embedding_coverage": dataset.embedding_coverage,
            }
    return indicators


def predictive_indicators(session: Session) -> dict[str, Any]:
    repo = PredictionRepository(session)
    indicators: dict[str, Any] = {}
    targets = {d.target_key for d in repo.list_datasets(limit=100)}
    models = repo.list_models(status="champion")
    for model in models:
        targets.add(model.target_key)
    for target_key in sorted(targets):
        champion = repo.champion_for(target_key)
        if champion is None:
            indicators[target_key] = {"champion": None}
            continue
        manifest = champion.manifest or {}
        oof = manifest.get("oof_metrics") or {}
        conformal = manifest.get("conformal") or {}
        indicators[target_key] = {
            "champion": True,
            "model_key": champion.model_key,
            "version": champion.version,
            "rmse": oof.get("rmse"),
            "mae": oof.get("mae"),
            "r2": oof.get("r2"),
            "spearman": oof.get("spearman"),
            "conformal_half_width": conformal.get("half_width"),
        }
    return indicators


def all_indicators(session: Session, session_id: str) -> dict[str, Any]:
    return {
        "evidence": evidence_indicators(session, session_id),
        "datasets": dataset_indicators(session),
        "predictive": predictive_indicators(session),
    }


def _compare(before: Any, after: Any, *, higher_is_better: bool = True) -> str:
    if before is None or after is None:
        return "inconclusive"
    if after == before:
        return "unchanged"
    improved = after > before if higher_is_better else after < before
    return "improved" if improved else "degraded"


def scorecard(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Per-area progress classification (no aggregate percentage)."""
    b_ev = before.get("evidence") or {}
    a_ev = after.get("evidence") or {}
    evidence_status = _compare(b_ev.get("verified_claims"), a_ev.get("verified_claims"))
    if evidence_status == "unchanged" and a_ev.get("contradictory_claims", 0) > b_ev.get(
        "contradictory_claims", 0
    ):
        evidence_status = "improved"  # contradictions surfaced = knowledge gained
    dataset_status = "unchanged"
    b_ds = before.get("datasets") or {}
    a_ds = after.get("datasets") or {}
    for target in set(b_ds) | set(a_ds):
        b = b_ds.get(target) or {}
        a = a_ds.get(target) or {}
        if (
            b.get("status") != "ready"
            and a.get("status") == "ready"
            or (a.get("observations") or 0) > (b.get("observations") or 0)
        ):
            dataset_status = "improved"
        elif (a.get("observations") or 0) < (b.get("observations") or 0):
            dataset_status = "degraded"
    predictive_status = "unchanged"
    uncertainty_status = "unchanged"
    b_pr = before.get("predictive") or {}
    a_pr = after.get("predictive") or {}
    for target in set(b_pr) | set(a_pr):
        b = b_pr.get(target) or {}
        a = a_pr.get(target) or {}
        cmp_rmse = _compare(b.get("rmse"), a.get("rmse"), higher_is_better=False)
        if cmp_rmse == "improved":
            predictive_status = "improved"
        elif cmp_rmse == "degraded" and predictive_status != "improved":
            predictive_status = "degraded"
        cmp_hw = _compare(
            b.get("conformal_half_width"),
            a.get("conformal_half_width"),
            higher_is_better=False,
        )
        if cmp_hw == "improved":
            uncertainty_status = "reduced"
        elif cmp_hw == "degraded" and uncertainty_status != "reduced":
            uncertainty_status = "increased"
    return {
        "evidence": evidence_status,
        "dataset_quality": dataset_status,
        "prediction_quality": predictive_status,
        "uncertainty": uncertainty_status,
        "deltas": {
            "verified_claims": (a_ev.get("verified_claims") or 0)
            - (b_ev.get("verified_claims") or 0),
            "applied_experiments": (a_ev.get("applied_experiments") or 0)
            - (b_ev.get("applied_experiments") or 0),
            "contradictory_claims": (a_ev.get("contradictory_claims") or 0)
            - (b_ev.get("contradictory_claims") or 0),
            "pending_review_claims": (a_ev.get("pending_review_claims") or 0)
            - (b_ev.get("pending_review_claims") or 0),
        },
    }
