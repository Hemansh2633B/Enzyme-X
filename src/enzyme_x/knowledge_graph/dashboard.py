"""Dashboard statistics (Phase 5 §7/§21) — actual DB values only, no fixtures.

Performance note (Phase 7 optimisation): every statistic is computed with
SQL aggregate queries (COUNT/GROUP BY) instead of loading whole tables
into Python. A previous implementation issued ~3 queries per protein plus
full-table scans (910 statements / ~136 ms at 300 proteins); the aggregate
implementation answers in a constant number of statements. Response shapes
are unchanged from the original implementation.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import String, case, cast, func, or_, select
from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment, Organism, Protein, Publication, Substrate
from enzyme_x.database.prediction_models import (
    PredictionDataset,
    PredictionLog,
    RegisteredModel,
)
from enzyme_x.database.protein_models import (
    ProteinEmbedding,
    ProteinFeatureSet,
    ProteinStructure,
)
from enzyme_x.database.research_models import (
    CandidateClaim,
    KnowledgeGap,
    ResearchHypothesis,
    ResearchIteration,
    ResearchSession,
)

_TERMINAL_SESSION_STATUSES = {"completed", "completed_with_limitations", "failed", "cancelled"}
_FAMILY_LABEL = func.coalesce(func.nullif(Protein.protein_family, ""), "(unclassified)")


def _as_int(value: Any) -> int:
    return int(value)


def _count(session: Session, model: Any, *conditions: Any) -> int:
    stmt = select(func.count()).select_from(model)
    if conditions:
        stmt = stmt.where(*conditions)
    return _as_int(session.scalar(stmt) or 0)


def _group_counts(session: Session, column: Any, *conditions: Any) -> dict[Any, int]:
    stmt = select(column, func.count()).group_by(column)
    if conditions:
        stmt = stmt.where(*conditions)
    return {key: _as_int(n) for key, n in session.execute(stmt).all()}


def _experiments_by_month(session: Session) -> dict[str, int]:
    dialect = session.bind.dialect.name if session.bind is not None else "sqlite"
    if dialect == "postgresql":
        month = func.to_char(Experiment.created_at, "YYYY-MM")
    else:
        month = func.strftime("%Y-%m", Experiment.created_at)
    stmt = (
        select(month, func.count())
        .where(Experiment.created_at.is_not(None))
        .group_by(month)
        .order_by(month)
    )
    return {str(key): _as_int(n) for key, n in session.execute(stmt).all()}


def overview(session: Session) -> dict[str, Any]:
    proteins_total = _count(session, Protein)
    experiments_total = _count(session, Experiment)
    sessions_by_status = _group_counts(session, ResearchSession.status)
    gaps_by_status = _group_counts(session, KnowledgeGap.status)
    active_sessions = sum(
        n for status, n in sessions_by_status.items() if status not in _TERMINAL_SESSION_STATUSES
    )
    open_gaps = sum(
        n for status, n in gaps_by_status.items() if status not in {"resolved", "archived"}
    )
    models_by_status = _group_counts(session, RegisteredModel.status)
    latest_iterations = list(
        session.scalars(
            select(ResearchIteration).order_by(ResearchIteration.created_at.desc()).limit(5)
        )
    )
    family_rows = session.execute(
        select(_FAMILY_LABEL, func.count()).group_by(_FAMILY_LABEL).order_by(func.count().desc())
    ).all()
    return {
        "proteins_total": proteins_total,
        "proteins_with_sequence": _count(
            session, Protein, Protein.sequence.is_not(None), Protein.sequence != ""
        ),
        "proteins_with_features": _as_int(
            session.scalar(select(func.count(func.distinct(ProteinFeatureSet.protein_id)))) or 0
        ),
        "publications_with_doi": _count(
            session, Publication, Publication.doi.is_not(None), Publication.doi != ""
        ),
        # Experiments created by promoting human-reviewed evidence imports
        # (source="evidence_import:<id>", Phase 6). The previous
        # implementation read a non-existent `review_status` attribute on
        # Experiment and therefore always reported 0.
        "experiments_reviewed": _count(
            session, Experiment, Experiment.source.like("evidence_import:%")
        ),
        "distinct_endpoints": _as_int(
            session.scalar(select(func.count(func.distinct(Experiment.endpoint)))) or 0
        ),
        "substrates_total": _count(session, Substrate),
        "organisms_total": _count(session, Organism),
        "proteins_by_family": {str(label): _as_int(n) for label, n in family_rows},
        "proteins_with_numeric_experiments": _as_int(
            session.scalar(
                select(func.count(func.distinct(Experiment.protein_id))).where(
                    Experiment.value.is_not(None)
                )
            )
            or 0
        ),
        "publications_total": _count(session, Publication),
        "experiments_total": experiments_total,
        "embeddings_available": _count(session, ProteinEmbedding),
        "structures_available": _count(session, ProteinStructure),
        "research_sessions_total": sum(sessions_by_status.values()),
        "research_sessions_active": active_sessions,
        "knowledge_gaps_open": open_gaps,
        "registered_models": sum(models_by_status.values()),
        "champion_models": _as_int(models_by_status.get("champion", 0)),
        "experiments_by_month": _experiments_by_month(session),
        "latest_iterations": [
            {
                "id": it.id,
                "session_id": it.session_id,
                "number": it.number,
                "result": it.result,
                "state": it.state,
                "created_at": it.created_at.isoformat() if it.created_at else None,
            }
            for it in latest_iterations
        ],
    }


def dataset_coverage(session: Session) -> dict[str, Any]:
    by_endpoint = _group_counts(session, Experiment.endpoint)
    numeric = Experiment.value.is_not(None)
    datasets: dict[str, Any] = {}
    for dataset in session.scalars(
        select(PredictionDataset)
        .order_by(PredictionDataset.target_key, PredictionDataset.version.desc())
        .limit(200)
    ):
        if dataset.target_key not in datasets:
            datasets[dataset.target_key] = {
                "dataset_id": dataset.id,
                "version": dataset.version,
                "status": dataset.status,
                "observations": dataset.observation_count,
                "proteins": dataset.protein_count,
                "publications": dataset.publication_count,
                "clusters": dataset.cluster_count,
                "embedding_coverage": dataset.embedding_coverage,
                "eligibility_reasons": (dataset.eligibility or {}).get("reasons"),
            }
    return {
        "experiments_by_endpoint": {str(k): _as_int(v) for k, v in by_endpoint.items()},
        "missing_metadata": {
            "without_unit": _count(
                session, Experiment, numeric, or_(Experiment.unit.is_(None), Experiment.unit == "")
            ),
            "without_conditions": _count(
                session,
                Experiment,
                numeric,
                Experiment.temperature_c.is_(None),
                Experiment.ph.is_(None),
                Experiment.duration_value.is_(None),
            ),
            "without_publication": _count(
                session,
                Experiment,
                numeric,
                or_(Experiment.publication_id.is_(None), Experiment.publication_id == ""),
            ),
            "non_numeric": _count(session, Experiment, Experiment.value.is_(None)),
        },
        "experiments_total": _count(session, Experiment),
        "latest_datasets_by_target": datasets,
    }


def protein_statistics(session: Session) -> dict[str, Any]:
    family_rows = session.execute(
        select(_FAMILY_LABEL, func.count()).group_by(_FAMILY_LABEL).order_by(func.count().desc())
    ).all()
    return {
        "proteins_by_family": {str(label): _as_int(n) for label, n in family_rows},
        "with_sequence": _count(
            session, Protein, Protein.sequence.is_not(None), Protein.sequence != ""
        ),
        "with_embedding": _as_int(
            session.scalar(select(func.count(func.distinct(ProteinEmbedding.protein_id)))) or 0
        ),
        "with_structure": _as_int(
            session.scalar(select(func.count(func.distinct(ProteinStructure.protein_id)))) or 0
        ),
        "with_feature_sets": _as_int(
            session.scalar(select(func.count(func.distinct(ProteinFeatureSet.protein_id)))) or 0
        ),
        "total": _count(session, Protein),
    }


def publication_statistics(session: Session) -> dict[str, Any]:
    year_label = case(
        (or_(Publication.publication_year.is_(None), Publication.publication_year == 0), "unknown"),
        else_=cast(Publication.publication_year, String),
    )
    by_year_rows = session.execute(
        select(year_label, func.count()).group_by(year_label).order_by(year_label)
    ).all()
    count_expr = func.count()
    top_rows = session.execute(
        select(Experiment.publication_id, Publication.id, Publication.title, count_expr.label("n"))
        .outerjoin(Publication, Publication.id == Experiment.publication_id)
        .where(Experiment.publication_id.is_not(None))
        .group_by(Experiment.publication_id, Publication.title)
        .order_by(count_expr.desc())
        .limit(10)
    ).all()
    return {
        "with_doi": _count(
            session, Publication, Publication.doi.is_not(None), Publication.doi != ""
        ),
        "publications_by_year": {str(k): _as_int(v) for k, v in by_year_rows},
        "total": _count(session, Publication),
        "publications_with_experiments": _as_int(
            session.scalar(
                select(func.count(func.distinct(Experiment.publication_id))).where(
                    Experiment.publication_id.is_not(None)
                )
            )
            or 0
        ),
        "top_by_experiments": [
            {
                "publication_id": pid,
                "title": (title or "")[:160] if pub_id is not None else None,
                "experiments": _as_int(n),
            }
            for pid, pub_id, title, n in top_rows
        ],
    }


def prediction_statistics(session: Session) -> dict[str, Any]:
    models_by_status = _group_counts(session, RegisteredModel.status)
    models_total = sum(models_by_status.values())
    champions: dict[str, Any] = {}
    for model in session.scalars(
        select(RegisteredModel)
        .where(RegisteredModel.status == "champion")
        .order_by(RegisteredModel.target_key, RegisteredModel.version.desc())
    ):
        if model.target_key not in champions:
            manifest = model.manifest or {}
            champions[model.target_key] = {
                "model_id": model.id,
                "model_key": model.model_key,
                "version": model.version,
                "oof": manifest.get("oof_metrics"),
                "conformal_half_width": (manifest.get("conformal") or {}).get("half_width"),
            }
    targets = {
        str(t) for t in session.scalars(select(PredictionDataset.target_key).distinct()).all()
    } | set(champions)
    for target in targets:
        champions.setdefault(target, {"champion": None})
    return {
        "registered_models": models_total,
        "models_total": models_total,
        "champion_models": _as_int(models_by_status.get("champion", 0)),
        "predictions_total": _count(session, PredictionLog),
        "datasets_total": _count(session, PredictionDataset),
        "models_by_status": {str(k): _as_int(v) for k, v in models_by_status.items()},
        "champions_by_target": champions,
    }


def research_statistics(session: Session) -> dict[str, Any]:
    sessions_by_status = _group_counts(session, ResearchSession.status)
    gaps_by_status = _group_counts(session, KnowledgeGap.status)
    gaps_by_category = _group_counts(session, KnowledgeGap.category)
    hypotheses_by_status = _group_counts(session, ResearchHypothesis.status)
    claims_by_status = _group_counts(session, CandidateClaim.status)
    return {
        "sessions_total": sum(sessions_by_status.values()),
        "gaps_total": sum(gaps_by_status.values()),
        "hypotheses_total": sum(hypotheses_by_status.values()),
        "hypotheses_supported": sum(
            n for status, n in hypotheses_by_status.items() if str(status).startswith("supported")
        ),
        "hypotheses_contradicted": _as_int(hypotheses_by_status.get("contradicted", 0)),
        "claims_total": sum(claims_by_status.values()),
        "sessions_by_status": {str(k): _as_int(v) for k, v in sessions_by_status.items()},
        "gaps_by_category": {str(k): _as_int(v) for k, v in gaps_by_category.items()},
        "gaps_by_status": {str(k): _as_int(v) for k, v in gaps_by_status.items()},
        "hypotheses_by_status": {str(k): _as_int(v) for k, v in hypotheses_by_status.items()},
        "candidate_claims_by_status": {str(k): _as_int(v) for k, v in claims_by_status.items()},
    }
