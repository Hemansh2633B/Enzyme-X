"""Knowledge-gap detection & prioritization (Phase 4 §6).

Deterministic rules over the Phase 1/2/3 stores — no LLM invents gaps.
Each gap has a stable ``gap_key`` so iterations update/resolve the same
record instead of duplicating it. Priorities come from fixed severity
weights per rule (rationale recorded), never from model preference.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import KnowledgeGapStatus
from enzyme_x.database.models import EvidenceClaim, Experiment, Protein
from enzyme_x.database.repositories import (
    PredictionRepository,
    ProteinIntelligenceRepository,
)
from enzyme_x.database.research_models import KnowledgeGap

_SEVERITY = {
    "experimental_data": 0.9,
    "machine_learning": 0.85,
    "protein": 0.8,
    "literature": 0.6,
}


def _priority(score: float) -> str:
    if score >= 0.8:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def _gap(
    *,
    key: str,
    category: str,
    title: str,
    description: str,
    score: float,
    related_protein_ids: list[str] | None = None,
    related_target: str | None = None,
    supporting_records: list[Any] | None = None,
) -> dict[str, Any]:
    return {
        "gap_key": key,
        "category": category,
        "title": title,
        "description": description,
        "priority": _priority(score),
        "priority_score": round(float(score), 3),
        "rationale": (
            f"Deterministic rule severity {_SEVERITY.get(category, 0.5)} × "
            f"rule weight {score / max(_SEVERITY.get(category, 0.5), 1e-9):.2f}; "
            "higher scores block dataset eligibility or model trust."
        ),
        "related_protein_ids": list(related_protein_ids or []),
        "related_target": related_target,
        "supporting_records": list(supporting_records or []),
    }


def detect_gaps(session: Session) -> list[dict[str, Any]]:
    """Run all deterministic gap rules against current DB state."""
    gaps: list[dict[str, Any]] = []
    intelligence_repo = ProteinIntelligenceRepository(session)
    proteins = session.query(Protein).order_by(Protein.id).all()
    experiments = session.query(Experiment).order_by(Experiment.id).all()
    experiments_by_protein: dict[str, list[Experiment]] = {}
    for exp in experiments:
        experiments_by_protein.setdefault(exp.protein_id, []).append(exp)

    for protein in proteins:
        label = protein.uniprot_accession or protein.name or protein.id[:8]
        protein_exps = experiments_by_protein.get(protein.id, [])
        if not protein.sequence:
            gaps.append(
                _gap(
                    key=f"protein_without_sequence:{protein.id}",
                    category="protein",
                    title=f"Missing sequence for {label}",
                    description=(
                        "Protein record has no stored sequence; Phase 2 features, "
                        "embeddings and Phase 3 modelling are impossible for it."
                    ),
                    score=0.9,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"protein_id": protein.id}],
                )
            )
        if not protein.uniprot_accession and not protein.source_id:
            gaps.append(
                _gap(
                    key=f"protein_identity_unresolved:{protein.id}",
                    category="protein",
                    title=f"Unresolved identity for {label}",
                    description=(
                        "Protein has neither a UniProt accession nor a source id; "
                        "literature matching and deduplication are unreliable."
                    ),
                    score=0.85,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"protein_id": protein.id}],
                )
            )
        if not protein_exps:
            gaps.append(
                _gap(
                    key=f"protein_without_experiments:{protein.id}",
                    category="experimental_data",
                    title=f"No experimental records for {label}",
                    description=(
                        "Protein is indexed but has no experimental assay records; "
                        "it cannot contribute training or validation evidence."
                    ),
                    score=0.65,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"protein_id": protein.id}],
                )
            )
            continue
        missing_unit = [e.id for e in protein_exps if e.value is not None and not e.unit]
        if missing_unit:
            gaps.append(
                _gap(
                    key=f"experiment_missing_unit:{protein.id}",
                    category="experimental_data",
                    title=f"Measurements without units for {label}",
                    description=(
                        "Numeric measurements lack reported units and therefore "
                        "cannot be normalized or modelled (Phase 3 rejects them)."
                    ),
                    score=0.85,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"experiment_ids": missing_unit}],
                )
            )
        missing_conditions = [
            e.id
            for e in protein_exps
            if e.value is not None
            and e.temperature_c is None
            and e.ph is None
            and e.duration_value is None
        ]
        if missing_conditions:
            gaps.append(
                _gap(
                    key=f"experiment_missing_conditions:{protein.id}",
                    category="experimental_data",
                    title=f"Measurements without assay conditions for {label}",
                    description=(
                        "Numeric measurements report no temperature, pH or duration; "
                        "cross-study comparability and condition modelling are limited."
                    ),
                    score=0.6,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"experiment_ids": missing_conditions}],
                )
            )
        non_numeric = [e.id for e in protein_exps if e.value is None and e.value_text]
        if non_numeric:
            gaps.append(
                _gap(
                    key=f"experiment_non_numeric_value:{protein.id}",
                    category="experimental_data",
                    title=f"Non-numeric/censored values for {label}",
                    description=(
                        "Some records carry free-text or censored values instead of "
                        "numbers; they are excluded from quantitative modelling."
                    ),
                    score=0.7,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"experiment_ids": non_numeric}],
                )
            )
        no_publication = [
            e.id for e in protein_exps if e.value is not None and not e.publication_id
        ]
        if no_publication:
            gaps.append(
                _gap(
                    key=f"experiment_missing_publication:{protein.id}",
                    category="literature",
                    title=f"Measurements without linked publications for {label}",
                    description=(
                        "Experimental records lack a linked primary publication; "
                        "provenance and publication-grouped validation are weakened."
                    ),
                    score=0.65,
                    related_protein_ids=[protein.id],
                    supporting_records=[{"experiment_ids": no_publication}],
                )
            )
        if protein.sequence:
            try:
                feature_sets = intelligence_repo.feature_sets_for(protein.id)
            except Exception:  # noqa: BLE001
                feature_sets = []
            if not feature_sets:
                gaps.append(
                    _gap(
                        key=f"protein_missing_descriptors:{protein.id}",
                        category="protein",
                        title=f"No stored descriptors for {label}",
                        description=(
                            "Sequence exists but no Phase 2 descriptor set is stored; "
                            "descriptor-block models must compute on the fly."
                        ),
                        score=0.4,
                        related_protein_ids=[protein.id],
                        supporting_records=[{"protein_id": protein.id}],
                    )
                )
            try:
                embeddings = intelligence_repo.embeddings_for(protein.id)
            except Exception:  # noqa: BLE001
                embeddings = []
            if not embeddings:
                gaps.append(
                    _gap(
                        key=f"protein_missing_embedding:{protein.id}",
                        category="protein",
                        title=f"No cached embedding for {label}",
                        description=(
                            "No Phase 2 embedding is cached; embedding-block "
                            "configurations will skip this protein."
                        ),
                        score=0.35,
                        related_protein_ids=[protein.id],
                        supporting_records=[{"protein_id": protein.id}],
                    )
                )

    if not proteins:
        gaps.append(
            _gap(
                key="protein_index_empty",
                category="protein",
                title="No proteins indexed",
                description=(
                    "The database contains no protein records. Literature retrieval "
                    "and Phase 1 ingestion (PAZy/UniProt/Europe PMC) must populate "
                    "the index before gap-driven research can proceed."
                ),
                score=0.95,
                supporting_records=[],
            )
        )

    # Literature backlog: pending Phase 1 evidence claims awaiting review.
    pending_claims = (
        session.query(EvidenceClaim)
        .filter(EvidenceClaim.review_status == "pending")
        .order_by(EvidenceClaim.id)
        .limit(50)
        .all()
    )
    if pending_claims:
        gaps.append(
            _gap(
                key="literature_pending_evidence_claims",
                category="literature",
                title="Evidence claims awaiting human review",
                description=(
                    f"{pending_claims.__len__()} Phase 1 evidence claims are still "
                    "pending review and cannot be treated as verified knowledge."
                ),
                score=0.55,
                supporting_records=[{"claim_ids": [c.id for c in pending_claims]}],
            )
        )

    # Machine-learning gaps from Phase 3 state.
    from enzyme_x.prediction.targets.registry import list_targets

    prediction_repo = PredictionRepository(session)
    for target in list_targets(enabled_only=True):
        datasets = prediction_repo.list_datasets(target.id, limit=1)
        latest = datasets[0] if datasets else None
        if latest is None or latest.status != "ready":
            reasons = (latest.eligibility or {}).get("reasons") if latest else ["no_dataset_built"]
            gaps.append(
                _gap(
                    key=f"ml_insufficient_training_data:{target.id}",
                    category="machine_learning",
                    title=f"Insufficient training data for {target.id}",
                    description=(
                        "Latest Phase 3 dataset is not training-ready "
                        f"({'; '.join(reasons or [])}). More independent experimental "
                        "evidence (proteins × publications × conditions) is required."
                    ),
                    score=0.9,
                    related_target=target.id,
                    supporting_records=[
                        {
                            "dataset_id": latest.id if latest else None,
                            "dataset_version": latest.version if latest else None,
                            "reasons": reasons,
                        }
                    ],
                )
            )
            continue
        champion = prediction_repo.champion_for(target.id)
        if champion is None:
            gaps.append(
                _gap(
                    key=f"ml_no_champion:{target.id}",
                    category="machine_learning",
                    title=f"No champion model for {target.id}",
                    description=(
                        "A ready dataset exists but no champion model has been "
                        "registered/promoted under leakage-safe validation."
                    ),
                    score=0.6,
                    related_target=target.id,
                    supporting_records=[{"dataset_id": latest.id}],
                )
            )
        else:
            spearman = ((champion.manifest or {}).get("oof_metrics") or {}).get("spearman")
            if isinstance(spearman, (int, float)) and spearman < 0.3:
                gaps.append(
                    _gap(
                        key=f"ml_weak_predictive_signal:{target.id}",
                        category="machine_learning",
                        title=f"Weak rank signal for {target.id}",
                        description=(
                            f"Champion OOF Spearman is {spearman:.2f}; predictions "
                            "rank enzymes poorly despite fitting. More/better "
                            "coverage evidence is needed before trusting rankings."
                        ),
                        score=0.65,
                        related_target=target.id,
                        supporting_records=[{"model_id": champion.id}],
                    )
                )
    # --- Sprint 6 gap additions (§18): calibration + material coverage ---
    # Uncertainty calibration: a champion without any recorded uncertainty
    # summary cannot support calibrated intervals; flag per target.
    for target in list_targets(enabled_only=True):
        champion = prediction_repo.champion_for(target.id)
        if champion is not None:
            uncertainty = (champion.manifest or {}).get("uncertainty_summary") or (
                champion.manifest or {}
            ).get("uncertainty")
            if not uncertainty:
                gaps.append(
                    _gap(
                        key=f"uncertainty_uncalibrated:{target.id}",
                        category="machine_learning",
                        title=f"No calibrated uncertainty for {target.id}",
                        description=(
                            "Champion exists but records no uncertainty summary; "
                            "conformal/coverage evidence is missing, so interval "
                            "claims for this endpoint are unsupported. Run the "
                            "uncertainty audit before prioritising by uncertainty."
                        ),
                        score=0.55,
                        related_target=target.id,
                        supporting_records=[{"model_id": champion.id}],
                    )
                )
    # Material characterisation: numeric experiments lacking both material
    # category and conditions cannot support condition-aware modelling.

    under_characterized = [
        e.id
        for e in experiments
        if e.value is not None
        and not e.material_category
        and e.temperature_c is None
        and e.ph is None
    ]
    if under_characterized:
        gaps.append(
            _gap(
                key="material_undercharacterized_experiments",
                category="experimental_data",
                title="Experiments lack material/condition characterisation",
                description=(
                    f"{len(under_characterized)} numeric experiments record neither a "
                    "material category nor assay conditions; condition-aware "
                    "modelling and candidate-context prioritisation are limited "
                    "for these observations."
                ),
                score=0.5,
                supporting_records=[{"experiment_ids_sample": under_characterized[:20]}],
            )
        )
    # Structure availability aggregate: proteins measured for a target but
    # without any structure block structural-feature modelling.
    measured_ids = {e.protein_id for e in experiments if e.value is not None}
    structureless = [
        pid for pid in sorted(measured_ids) if not intelligence_repo.structures_for(pid)
    ]
    if measured_ids and len(structureless) / max(len(measured_ids), 1) > 0.5:
        gaps.append(
            _gap(
                key="structure_coverage_low",
                category="protein",
                title="Low structure coverage among measured proteins",
                description=(
                    f"{len(structureless)}/{len(measured_ids)} experimentally measured "
                    "proteins have no stored structure; structural features are "
                    "unavailable for most of the modelling population. Retrieval "
                    "before prediction (§24 ordering) may close this cheaply."
                ),
                score=0.45,
                related_protein_ids=structureless[:50],
            )
        )
    gaps.sort(key=lambda g: g["priority_score"], reverse=True)
    return gaps


def persist_gaps(
    session: Session,
    session_id: str,
    detected: list[dict[str, Any]],
    *,
    iteration_number: int,
) -> dict[str, Any]:
    """Upsert detected gaps; resolve previously-open gaps no longer detected."""
    from enzyme_x.database.repositories import ResearchRepository

    repo = ResearchRepository(session)
    created = updated = resolved = 0
    detected_keys = set()
    for spec in detected:
        detected_keys.add(spec["gap_key"])
        existing = repo.gap_by_key(session_id, spec["gap_key"])
        if existing is None:
            session.add(
                KnowledgeGap(
                    session_id=session_id,
                    first_seen_iteration=iteration_number,
                    last_seen_iteration=iteration_number,
                    status=KnowledgeGapStatus.IDENTIFIED.value,
                    **spec,
                )
            )
            created += 1
        else:
            for field in (
                "category",
                "title",
                "description",
                "priority",
                "priority_score",
                "rationale",
                "related_protein_ids",
                "related_target",
                "supporting_records",
            ):
                setattr(existing, field, spec[field])
            existing.last_seen_iteration = iteration_number
            if existing.status in {
                KnowledgeGapStatus.RESOLVED.value,
                KnowledgeGapStatus.ARCHIVED.value,
            }:
                existing.status = KnowledgeGapStatus.IDENTIFIED.value
                existing.resolution_evidence = []
            updated += 1
    session.flush()
    open_gaps = (
        session.query(KnowledgeGap)
        .filter(
            KnowledgeGap.session_id == session_id,
            KnowledgeGap.status.in_(
                [
                    KnowledgeGapStatus.IDENTIFIED.value,
                    KnowledgeGapStatus.UNDER_INVESTIGATION.value,
                    KnowledgeGapStatus.UNRESOLVED.value,
                ]
            ),
        )
        .all()
    )
    for gap in open_gaps:
        if gap.gap_key not in detected_keys:
            gap.status = KnowledgeGapStatus.RESOLVED.value
            evidence = list(gap.resolution_evidence or [])
            evidence.append(
                {"iteration": iteration_number, "note": "no longer detected by gap rules"}
            )
            gap.resolution_evidence = evidence
            resolved += 1
    session.commit()
    return {"created": created, "updated": updated, "resolved": resolved, "detected": len(detected)}
