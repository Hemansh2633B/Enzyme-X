"""Candidate-claim persistence shared by the EGIR orchestrator and the workflow runner.

Both drivers stage claims from the same deterministic extractors and must deduplicate them
the same way, so the key derivation and the insert path live here rather than in either
caller. Nothing in this module decides *whether* a claim is true: verification and
eligibility stay in :mod:`enzyme_x.research.verification`.
"""

from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import CandidateClaimStatus
from enzyme_x.database.models import Publication
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import CandidateClaim, ResearchIteration, ResearchSession


def candidate_dedup_key(candidate: dict[str, Any], publication_id: str | None) -> str:
    """Stable identity of a candidate claim (source + measurement identity)."""

    material = "|".join(
        [
            str(publication_id or ""),
            str(candidate.get("protein_uniprot_accession") or candidate.get("protein_id") or ""),
            str(candidate.get("substrate_name") or ""),
            str(candidate.get("endpoint") or ""),
            str(candidate.get("value") if candidate.get("value") is not None else ""),
            str(candidate.get("unit") or ""),
            str(candidate.get("extracted_text") or ""),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def persist_candidates(
    session: Session,
    session_row: ResearchSession,
    iteration: ResearchIteration,
    publication: Publication,
    candidates: list[dict[str, Any]],
    search_id: str | None,
    *,
    repository: ResearchRepository | None = None,
) -> tuple[int, int, list[CandidateClaim]]:
    """Insert the new candidates for one publication; duplicates are counted, not re-added."""

    repo = repository or ResearchRepository(session)
    created = 0
    duplicates = 0
    claims: list[CandidateClaim] = []
    for candidate in candidates:
        key = candidate_dedup_key(candidate, publication.id)
        if repo.claim_by_dedup(key) is not None:
            duplicates += 1
            continue
        claim = CandidateClaim(
            session_id=session_row.id,
            iteration_id=iteration.id,
            search_id=search_id,
            publication_id=publication.id,
            protein_id=candidate.get("protein_id"),
            claim_type=candidate.get("claim_type") or "substrate_activity",
            endpoint=candidate.get("endpoint"),
            value=candidate.get("value"),
            value_text=candidate.get("value_text"),
            unit=candidate.get("unit"),
            conditions=dict(candidate.get("conditions") or {}),
            assay_method=candidate.get("assay_method"),
            degradation_products=list(candidate.get("degradation_products") or []),
            substrate_name=candidate.get("substrate_name"),
            material_category=candidate.get("material_category"),
            extracted_text=candidate.get("extracted_text"),
            evidence_type=candidate.get("evidence_type") or "literature_assertion",
            extraction_method=candidate.get("extraction_method") or "deterministic",
            confidence=candidate.get("confidence"),
            status=CandidateClaimStatus.DISCOVERED.value,
            raw_payload=dict(candidate.get("raw_payload") or {}),
            dedup_key=key,
        )
        session.add(claim)
        session.flush()
        created += 1
        claims.append(claim)
    session.commit()
    return created, duplicates, claims
