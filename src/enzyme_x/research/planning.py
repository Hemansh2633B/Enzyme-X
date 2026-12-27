"""Research question generation & prioritization (Phase 4 §7).

Deterministic templates turn each high-priority gap into a focused,
answerable question with explicit sources, success criteria and a bounded
retrieval budget. Prioritization inherits the gap's rule-based score —
an LLM may *word* questions (optional), but never re-rank them by taste.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import KnowledgeGapStatus, ResearchQuestionStatus
from enzyme_x.database.models import Protein
from enzyme_x.database.research_models import ResearchQuestion
from enzyme_x.prediction.targets.registry import get_target

_CATEGORY_SOURCES: dict[str, list[str]] = {
    "protein": ["uniprot", "europe_pmc", "pazy"],
    "experimental_data": ["europe_pmc", "pazy"],
    "literature": ["europe_pmc"],
    "machine_learning": ["europe_pmc", "pazy"],
}

_CATEGORY_EVIDENCE: dict[str, list[str]] = {
    "protein": ["protein_record", "publication"],
    "experimental_data": ["experimental_measurement"],
    "literature": ["primary_publication"],
    "machine_learning": ["experimental_measurement", "dataset_audit"],
}


def _protein_label(session: Session, protein_id: str) -> str:
    protein = session.get(Protein, protein_id)
    if protein is None:
        return protein_id[:8]
    return protein.uniprot_accession or protein.name or protein.id[:8]


def _queries_for(session: Session, gap: dict[str, Any]) -> list[str]:
    category = gap["category"]
    target = get_target(gap.get("related_target") or "")
    endpoint_terms: list[str] = []
    if target is not None:
        endpoint_terms = [target.name.lower(), target.id.replace("_", " ")]
    labels = [_protein_label(session, pid) for pid in gap.get("related_protein_ids") or []]
    base_terms = " ".join([*labels, *endpoint_terms]).strip() or "PETase PET degradation"
    queries = [f"{base_terms} experimental measurement"]
    if category in {"experimental_data", "literature"}:
        queries.append(f"{base_terms} quantitative degradation assay conditions")
    if category == "protein":
        queries.append(f"{base_terms} sequence characterization")
    if category == "machine_learning":
        queries.append(f"{base_terms} PET degradation kinetics temperature pH")
    return queries[:3]


def question_for_gap(session: Session, gap: Any) -> dict[str, Any]:
    """Build one focused research question spec from a gap row/dict."""
    spec = (
        gap
        if isinstance(gap, dict)
        else {
            "gap_key": gap.gap_key,
            "category": gap.category,
            "title": gap.title,
            "description": gap.description,
            "priority": gap.priority,
            "priority_score": gap.priority_score,
            "rationale": gap.rationale,
            "related_protein_ids": list(gap.related_protein_ids or []),
            "related_target": gap.related_target,
        }
    )
    category = spec["category"]
    labels = [_protein_label(session, pid) for pid in spec.get("related_protein_ids") or []]
    label_text = ", ".join(labels) if labels else "the indexed PET-degrading enzymes"
    target_spec = get_target(spec.get("related_target") or "")
    endpoint_text = (
        f" for the `{target_spec.id}` target ({target_spec.name}, {target_spec.canonical_unit})"
        if target_spec is not None
        else ""
    )
    if category == "experimental_data":
        question = (
            f"Which primary studies report quantitative PET degradation measurements "
            f"for {label_text}{endpoint_text}, and do they document original units "
            f"and assay conditions (temperature, pH, duration, enzyme loading)?"
        )
        expected = (
            "Candidate experimental measurements with provenance, units and "
            "conditions, or an explicit finding that none are indexed."
        )
        success = (
            "At least one verifiable candidate measurement with unit + "
            "conditions, or a documented negative search."
        )
    elif category == "protein":
        question = (
            f"What primary literature resolves the identity and sequence of {label_text}, "
            f"and which enzyme family does it belong to?"
        )
        expected = "Identity/sequence evidence or an explicit unresolved-identity finding."
        success = (
            "Accession-level identity confirmed from a retrieved source, or documented absence."
        )
    elif category == "literature":
        question = (
            f"Which primary publications directly support the experimental claims "
            f"currently lacking linked sources for {label_text}?"
        )
        expected = "Linked primary publications (DOI/PMID) for previously unlinked claims."
        success = (
            "Each targeted claim gains a retrieved primary source or is "
            "classified insufficient_information."
        )
    else:  # machine_learning
        question = (
            f"What additional experimental measurements{endpoint_text} would most "
            f"improve training coverage across independent proteins, sequence clusters "
            f"and publications beyond the currently indexed dataset?"
        )
        expected = (
            "Candidate measurements from under-represented "
            "clusters/publications, ranked by expected coverage gain."
        )
        success = (
            "New verified measurements that increase eligible "
            "proteins/clusters/publications, or a documented saturation finding."
        )
    # Sprint 6 §13 enrichment: every question carries scope, evidence
    # requirements, validation criteria and a resource budget hint.
    # These extra keys are filtered before persistence (plan_questions)
    # and consumed by the research-cycle planner / reports.
    _analyses = {
        "experimental_data": ["literature_retrieval", "claim_extraction", "claim_verification"],
        "protein": ["literature_retrieval", "identity_resolution", "protein_intelligence"],
        "literature": ["literature_retrieval", "source_linking", "claim_verification"],
        "machine_learning": [
            "candidate_pool",
            "active_learning_ranking",
            "prediction_with_uncertainty",
        ],
    }.get(category, ["literature_retrieval"])
    return {
        "question": question,
        "objective": spec["title"],
        "scope": {
            "proteins": list(spec.get("related_protein_ids") or []),
            "target": spec.get("related_target"),
            "category": category,
        },
        "available_evidence": {
            "rationale": spec.get("rationale") or "",
            "supporting_records": spec.get("supporting_records"),
            "evidence_types": list(_CATEGORY_EVIDENCE.get(category, [])),
        },
        "missing_information": spec.get("description") or "",
        "required_analyses": _analyses,
        "evidence_requirements": (
            "Verifiable source references (DOI/PMID + location) for every factual "
            "claim; verification state recorded; contradictions retained."
        ),
        "validation_criteria": success,
        "resource_budget": {
            "max_searches": 2,
            "max_publications": 10,
            "compute_tier": "retrieval_first",
            "note": "Cheap evidence retrieval precedes any expensive computation (§24).",
        },
        "protein_ids": list(spec.get("related_protein_ids") or []),
        "target_endpoint": spec.get("related_target"),
        "evidence_types": list(_CATEGORY_EVIDENCE.get(category, [])),
        "sources": list(_CATEGORY_SOURCES.get(category, ["europe_pmc"])),
        "expected_output": expected,
        "success_criteria": success,
        "retrieval_budget": {"max_searches": 2, "max_publications": 10},
        "search_queries": _queries_for(session, spec),
        "priority": spec.get("priority") or "medium",
        "priority_score": float(spec.get("priority_score") or 0.0),
        "rationale": spec.get("rationale") or "",
    }


def plan_questions(
    session: Session,
    session_id: str,
    iteration_id: str | None,
    gaps: list[Any],
    *,
    max_questions: int,
) -> list[ResearchQuestion]:
    """Persist questions for the top open gaps (already score-sorted)."""
    created: list[ResearchQuestion] = []
    usable = [
        g
        for g in gaps
        if getattr(g, "status", None)
        not in {KnowledgeGapStatus.RESOLVED.value, KnowledgeGapStatus.ARCHIVED.value}
    ]
    _columns = set(ResearchQuestion.__table__.columns.keys())
    for gap in usable[:max_questions]:
        spec_all = question_for_gap(session, gap)
        spec = {k: v for k, v in spec_all.items() if k in _columns}
        row = ResearchQuestion(
            session_id=session_id,
            iteration_id=iteration_id,
            gap_id=gap.id,
            status=ResearchQuestionStatus.PLANNED.value,
            **spec,
        )
        session.add(row)
        created.append(row)
        gap.status = KnowledgeGapStatus.UNDER_INVESTIGATION.value
    session.commit()
    for row in created:
        session.refresh(row)
    return created
