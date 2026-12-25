"""Dashboard statistics (Phase 5 §7/§21) — actual DB values only, no fixtures."""

from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment, Organism, Protein, Publication, Substrate
from enzyme_x.database.prediction_models import PredictionLog
from enzyme_x.database.repositories import (
    PredictionRepository,
    ProteinIntelligenceRepository,
    ResearchRepository,
)
from enzyme_x.database.research_models import ResearchIteration


def _monthly_experiments(experiments: list[Experiment]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for exp in experiments:
        stamp = getattr(exp, "created_at", None)
        if stamp is not None:
            counts[stamp.strftime("%Y-%m")] += 1
    return dict(sorted(counts.items()))


def overview(session: Session) -> dict[str, Any]:
    proteins = session.query(Protein).all()
    experiments = session.query(Experiment).all()
    characterized = {e.protein_id for e in experiments if e.value is not None}
    intel = ProteinIntelligenceRepository(session)
    embeddings = 0
    structures = 0
    for protein in proteins:
        embeddings += len(intel.embeddings_for(protein.id))
        structures += len(intel.structures_for(protein.id))
    research = ResearchRepository(session)
    sessions = research.list_sessions(limit=500)
    active = [
        s
        for s in sessions
        if s.status not in {"completed", "completed_with_limitations", "failed", "cancelled"}
    ]
    open_gaps = [
        g for g in research.gaps_for(limit=1000) if g.status not in {"resolved", "archived"}
    ]
    pred = PredictionRepository(session)
    models = pred.list_models(limit=500)
    latest_iterations = (
        session.query(ResearchIteration)
        .order_by(ResearchIteration.created_at.desc())
        .limit(5)
        .all()
    )
    publications = session.query(Publication).all()
    return {
        "proteins_total": len(proteins),
        "proteins_with_sequence": sum(1 for p in proteins if p.sequence),
        "proteins_with_features": sum(
            1 for protein in proteins if intel.feature_sets_for(protein.id)
        ),
        "publications_with_doi": sum(1 for pub in publications if pub.doi),
        "experiments_reviewed": sum(
            1 for e in experiments if getattr(e, "review_status", None) == "accepted"
        ),
        "distinct_endpoints": len({e.endpoint for e in experiments}),
        "substrates_total": session.query(Substrate).count(),
        "organisms_total": session.query(Organism).count(),
        "proteins_by_family": dict(
            Counter(p.protein_family or "(unclassified)" for p in proteins).most_common()
        ),
        "proteins_with_numeric_experiments": len(characterized),
        "publications_total": session.query(Publication).count(),
        "experiments_total": len(experiments),
        "embeddings_available": embeddings,
        "structures_available": structures,
        "research_sessions_total": len(sessions),
        "research_sessions_active": len(active),
        "knowledge_gaps_open": len(open_gaps),
        "registered_models": len(models),
        "champion_models": sum(1 for m in models if m.status == "champion"),
        "experiments_by_month": _monthly_experiments(experiments),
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
    pred = PredictionRepository(session)
    experiments = session.query(Experiment).all()
    by_endpoint: Counter[str] = Counter(e.endpoint for e in experiments)
    missing = {
        "without_unit": sum(1 for e in experiments if e.value is not None and not e.unit),
        "without_conditions": sum(
            1
            for e in experiments
            if e.value is not None
            and e.temperature_c is None
            and e.ph is None
            and e.duration_value is None
        ),
        "without_publication": sum(
            1 for e in experiments if e.value is not None and not e.publication_id
        ),
        "non_numeric": sum(1 for e in experiments if e.value is None),
    }
    datasets: dict[str, Any] = {}
    for dataset in pred.list_datasets(limit=200):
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
        "experiments_by_endpoint": dict(by_endpoint),
        "missing_metadata": missing,
        "experiments_total": len(experiments),
        "latest_datasets_by_target": datasets,
    }


def protein_statistics(session: Session) -> dict[str, Any]:
    proteins = session.query(Protein).all()
    intel = ProteinIntelligenceRepository(session)
    by_family = Counter(p.protein_family or "(unclassified)" for p in proteins)
    with_embedding = 0
    with_structure = 0
    with_features = 0
    for protein in proteins:
        if intel.embeddings_for(protein.id):
            with_embedding += 1
        if intel.structures_for(protein.id):
            with_structure += 1
        if intel.feature_sets_for(protein.id):
            with_features += 1
    return {
        "proteins_by_family": dict(by_family.most_common()),
        "with_sequence": sum(1 for p in proteins if p.sequence),
        "with_embedding": with_embedding,
        "with_structure": with_structure,
        "with_feature_sets": with_features,
        "total": len(proteins),
    }


def publication_statistics(session: Session) -> dict[str, Any]:
    publications = session.query(Publication).all()
    experiments = session.query(Experiment).all()
    by_year: Counter[str] = Counter(str(p.publication_year or "unknown") for p in publications)
    exp_by_pub: Counter[str] = Counter(e.publication_id for e in experiments if e.publication_id)
    pubs_by_id = {p.id: p for p in publications}
    top = [
        {
            "publication_id": pid,
            "title": (pubs_by_id[pid].title or "")[:160] if pid in pubs_by_id else None,
            "experiments": count,
        }
        for pid, count in exp_by_pub.most_common(10)
    ]
    return {
        "with_doi": sum(1 for p in publications if p.doi),
        "publications_by_year": dict(sorted(by_year.items())),
        "total": len(publications),
        "publications_with_experiments": len(exp_by_pub),
        "top_by_experiments": top,
    }


def prediction_statistics(session: Session) -> dict[str, Any]:
    pred = PredictionRepository(session)
    models = pred.list_models(limit=500)
    champions: dict[str, Any] = {}
    for model in models:
        if model.status == "champion" and model.target_key not in champions:
            manifest = model.manifest or {}
            champions[model.target_key] = {
                "model_id": model.id,
                "model_key": model.model_key,
                "version": model.version,
                "oof": manifest.get("oof_metrics"),
                "conformal_half_width": (manifest.get("conformal") or {}).get("half_width"),
            }
    targets = {d.target_key for d in pred.list_datasets(limit=200)} | set(champions)
    for target in targets:
        champions.setdefault(target, {"champion": None})
    return {
        "registered_models": len(models),
        "models_total": len(models),
        "champion_models": sum(1 for m in models if m.status == "champion"),
        "predictions_total": session.query(PredictionLog).count(),
        "datasets_total": len(pred.list_datasets(limit=200)),
        "models_by_status": dict(Counter(m.status for m in models)),
        "champions_by_target": champions,
    }


def research_statistics(session: Session) -> dict[str, Any]:
    research = ResearchRepository(session)
    sessions = research.list_sessions(limit=500)
    gaps = research.gaps_for(limit=1000)
    hypotheses = research.hypotheses_for(limit=1000)
    hypotheses_by_status = Counter(h.status for h in hypotheses)
    claims = research.claims_for(limit=1000)
    return {
        "sessions_total": len(sessions),
        "gaps_total": len(gaps),
        "hypotheses_total": len(hypotheses),
        "hypotheses_supported": sum(
            c for status, c in hypotheses_by_status.items() if str(status).startswith("supported")
        ),
        "hypotheses_contradicted": hypotheses_by_status.get("contradicted", 0),
        "claims_total": len(claims),
        "sessions_by_status": dict(Counter(s.status for s in sessions)),
        "gaps_by_category": dict(Counter(g.category for g in gaps)),
        "gaps_by_status": dict(Counter(g.status for g in gaps)),
        "hypotheses_by_status": dict(Counter(h.status for h in hypotheses)),
        "candidate_claims_by_status": dict(Counter(c.status for c in claims)),
    }
