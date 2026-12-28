"""Staging extracted claims into the existing candidate-claim workflow.

This layer is the *only* place literature becomes rows, and it writes exactly two
tables:

``candidate_claims``
    the existing Phase 4 staging table, unverified by definition;
``literature_evidence_spans``
    the new evidence contract row (version, xpath, quote, checksums, unit
    governance, extraction provenance, reviewer status).

It never writes ``experiments`` or ``evidence_claims``. Promotion stays with the
existing deterministic verification pipeline plus EGIR approval, which is why
every staged claim is passed through ``verify_and_audit`` before the transaction
closes.

Two candidates are refused outright rather than staged:

* a candidate whose quote cannot be located in the source text
  (``evidence_span_mismatch``) — a fabricated or drifted span is not evidence;
* a candidate from a retracted work (``retracted_source``).
"""

from __future__ import annotations

from typing import Any

from pydantic import Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.core.enums import CandidateClaimStatus, EvidenceType
from enzyme_x.database.literature_models import LiteratureEvidenceSpan
from enzyme_x.database.models import Publication
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.extraction.schemas import evidence_dedup_key
from enzyme_x.literature.errors import StagingError
from enzyme_x.literature.extraction import ClaimCandidate
from enzyme_x.literature.fulltext import FullTextDocument
from enzyme_x.literature.records import LiteratureModel, LiteratureWork
from enzyme_x.research.verification import verify_and_audit


class StagedClaim(LiteratureModel):
    claim_id: str
    span_id: str
    claim_type: str
    status: str
    review_status: str
    confidence: float | None = None
    quote: str
    xpath: str | None = None
    section: str | None = None
    unit_status: str = "not_applicable"
    normalized_value: float | None = None
    normalized_unit: str | None = None
    reported_value: float | None = None
    reported_unit: str | None = None
    flags: list[str] = Field(default_factory=list)


class RejectedClaim(LiteratureModel):
    reason: str
    detail: str | None = None
    quote: str | None = None
    xpath: str | None = None
    claim_type: str | None = None
    similarity: float | None = None


class StagingResult(LiteratureModel):
    session_id: str
    publication_id: str | None = None
    work_id: str
    staged: list[StagedClaim] = Field(default_factory=list)
    duplicates: int = 0
    rejected: list[RejectedClaim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    verification_pipeline: str = "deterministic_verification_pipeline"

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "publication_id": self.publication_id,
            "work_id": self.work_id,
            "staged_count": len(self.staged),
            "duplicates": self.duplicates,
            "rejected_count": len(self.rejected),
            "rejected_reasons": sorted({item.reason for item in self.rejected}),
            "claims_awaiting_review": sum(
                1 for item in self.staged if item.review_status == "pending"
            ),
            "warnings": list(self.warnings),
            "pipeline": self.verification_pipeline,
        }


def _source_location(candidate: ClaimCandidate) -> dict[str, Any]:
    span = candidate.span
    return {
        **span.to_location(),
        "locator": f"{span.section or 'body'} / {span.xpath or 'unknown'}",
        "quote_checksum": span.quote_checksum,
        "source_checksum": span.source_checksum,
        "match": span.match,
        "status": span.status,
    }


def _claim_content(candidate: ClaimCandidate) -> dict[str, Any]:
    return {
        "assertion": candidate.quote[:400],
        "substrate": candidate.substrate,
        "endpoint": candidate.endpoint,
        "reported_value": candidate.reported_value,
        "reported_unit": candidate.reported_unit,
        "normalized_value": candidate.normalized_value,
        "normalized_unit": candidate.normalized_unit,
        "unit_status": candidate.unit_status,
        "assay_method": candidate.assay_method,
        "conditions": dict(candidate.conditions),
        "degradation_products": list(candidate.degradation_products),
        "enzyme_mentions": list(candidate.enzyme_mentions),
        "flags": list(candidate.flags),
    }


def _span_row(
    candidate: ClaimCandidate,
    *,
    claim: CandidateClaim | None,
    publication: Publication | None,
    work: LiteratureWork,
    version: str | None,
    provider: str | None,
) -> LiteratureEvidenceSpan:
    span = candidate.span
    return LiteratureEvidenceSpan(
        candidate_claim_id=claim.id if claim is not None else None,
        publication_id=publication.id if publication is not None else None,
        work_id=work.work_id,
        publication_version=version,
        doi=work.identifiers.doi,
        pmid=work.identifiers.pmid,
        pmcid=work.identifiers.pmcid,
        source_provider=provider,
        section=span.section,
        xpath=span.xpath,
        paragraph_index=span.paragraph_index,
        page=span.page,
        char_start=span.char_start,
        char_end=span.char_end,
        quote=candidate.quote,
        quote_checksum=span.quote_checksum,
        source_checksum=span.source_checksum,
        span_status=span.status,
        span_match=span.match,
        span_similarity=span.similarity,
        span_verification={
            "status": span.status,
            "match": span.match,
            "similarity": span.similarity,
            "offset_basis": span.offset_basis,
            "document_checksum": span.document_checksum,
        },
        claim_type=candidate.claim_type,
        substrate=candidate.substrate,
        material_category=candidate.material_category,
        endpoint=candidate.endpoint,
        reported_value=candidate.reported_value,
        reported_unit=candidate.reported_unit,
        reported_text=candidate.reported_text,
        normalized_value=candidate.normalized_value,
        normalized_unit=candidate.normalized_unit,
        unit_status=candidate.unit_status,
        unit_reason=candidate.unit_reason,
        mapped_target=candidate.mapped_target,
        conditions=dict(candidate.conditions),
        assay_method=candidate.assay_method,
        degradation_products=list(candidate.degradation_products),
        protein_accession=candidate.protein_accession,
        protein_mapping_status=candidate.protein_mapping_status,
        extraction_method=candidate.extraction_method,
        model_name=candidate.model_name,
        prompt_version=candidate.prompt_version,
        confidence=candidate.confidence,
        confidence_components=dict(candidate.confidence_components),
        flags=list(candidate.flags),
        verification={},
        reviewer_status=candidate.review_status,
    )


def stage_candidates(
    db: Session,
    *,
    session_id: str,
    candidates: list[ClaimCandidate],
    work: LiteratureWork,
    publication: Publication | None = None,
    document: FullTextDocument | None = None,
    iteration_id: str | None = None,
    search_id: str | None = None,
    protein_id: str | None = None,
    version: str | None = None,
    source_provider: str | None = None,
    verify: bool = True,
    commit: bool = True,
) -> StagingResult:
    """Stage claim candidates as unverified rows, with their evidence contract."""
    if not session_id:
        raise StagingError("staging requires an EGIR session_id")
    if publication is None and work.identifiers.doi:
        publication = db.scalar(select(Publication).where(Publication.doi == work.identifiers.doi))
    if publication is None and (work.identifiers.pmid or work.identifiers.pmcid):
        clauses = []
        if work.identifiers.pmid:
            clauses.append(Publication.pmid == work.identifiers.pmid)
        if work.identifiers.pmcid:
            clauses.append(Publication.pmcid == work.identifiers.pmcid)
        publication = db.scalar(select(Publication).where(*clauses))

    result = StagingResult(
        session_id=session_id,
        publication_id=publication.id if publication is not None else None,
        work_id=work.work_id,
    )
    if publication is None:
        result.warnings.append(
            "no stored publication matched this work; claims are staged without a "
            "publication_id and will not pass verification until metadata is ingested"
        )
    if work.is_retracted:
        for candidate in candidates:
            result.rejected.append(
                RejectedClaim(
                    reason="retracted_source",
                    detail="the work is retracted; its claims are not staged",
                    quote=candidate.quote[:300],
                    xpath=candidate.span.xpath,
                    claim_type=candidate.claim_type,
                )
            )
        return result

    if document is not None and document.source_checksum:
        mismatched = [
            candidate
            for candidate in candidates
            if candidate.span.source_checksum
            and candidate.span.source_checksum != document.source_checksum
        ]
        if mismatched:
            result.warnings.append(
                f"{len(mismatched)} candidate(s) were extracted from a different document "
                "checksum than the one supplied for staging"
            )

    for candidate in candidates:
        if candidate.span.status != "verified":
            result.rejected.append(
                RejectedClaim(
                    reason="evidence_span_mismatch",
                    detail="the quote could not be located in the source text",
                    quote=candidate.quote[:300],
                    xpath=candidate.span.xpath,
                    claim_type=candidate.claim_type,
                    similarity=candidate.span.similarity,
                )
            )
            continue
        if candidate.extraction_method == "model_assisted" and candidate.span.status != "verified":
            result.rejected.append(
                RejectedClaim(
                    reason="model_claim_not_verifiable",
                    quote=candidate.quote[:300],
                    claim_type=candidate.claim_type,
                )
            )
            continue

        dedup = evidence_dedup_key(
            protein_id=protein_id,
            publication_id=publication.id if publication is not None else None,
            claim_type=candidate.claim_type,
            content=_claim_content(candidate),
            extracted_text=candidate.quote,
        )
        existing = db.scalar(select(CandidateClaim).where(CandidateClaim.dedup_key == dedup))
        if existing is not None:
            result.duplicates += 1
            continue

        claim = CandidateClaim(
            session_id=session_id,
            iteration_id=iteration_id,
            search_id=search_id,
            publication_id=publication.id if publication is not None else None,
            protein_id=protein_id,
            claim_type=candidate.claim_type,
            endpoint=candidate.endpoint,
            value=candidate.reported_value,
            value_text=candidate.reported_text,
            unit=candidate.reported_unit,
            conditions=dict(candidate.conditions),
            assay_method=candidate.assay_method,
            degradation_products=list(candidate.degradation_products),
            substrate_name=candidate.substrate,
            material_category=candidate.material_category,
            extracted_text=candidate.quote,
            source_location=_source_location(candidate),
            evidence_type=EvidenceType.LITERATURE_ASSERTION.value,
            extraction_method=candidate.extraction_method,
            confidence=candidate.confidence,
            status=CandidateClaimStatus.DISCOVERED.value,
            review_status="pending",
            raw_payload={
                "work_id": work.work_id,
                "publication_version": version,
                "normalized_value": candidate.normalized_value,
                "normalized_unit": candidate.normalized_unit,
                "unit_status": candidate.unit_status,
                "unit_reason": candidate.unit_reason,
                "mapped_target": candidate.mapped_target,
                "protein_accession": candidate.protein_accession,
                "protein_mapping_status": candidate.protein_mapping_status,
                "model_name": candidate.model_name,
                "prompt_version": candidate.prompt_version,
                "flags": list(candidate.flags),
            },
            dedup_key=dedup,
        )
        db.add(claim)
        db.flush()

        span_row = _span_row(
            candidate,
            claim=claim,
            publication=publication,
            work=work,
            version=version,
            provider=source_provider,
        )
        db.add(span_row)
        db.flush()

        if verify:
            verification = verify_and_audit(db, claim)
            contract = {
                "work_id": work.work_id,
                "publication_version": version,
                "doi": work.identifiers.doi,
                "pmid": work.identifiers.pmid,
                "pmcid": work.identifiers.pmcid,
                "span_id": span_row.id,
                "xpath": span_row.xpath,
                "section": span_row.section,
                "span_status": span_row.span_status,
                "quote_checksum": span_row.quote_checksum,
                "source_checksum": span_row.source_checksum,
                "unit_status": span_row.unit_status,
                "unit_reason": span_row.unit_reason,
                "extraction_method": span_row.extraction_method,
                "model_name": span_row.model_name,
                "prompt_version": span_row.prompt_version,
                "confidence": span_row.confidence,
                "confidence_components": dict(span_row.confidence_components),
                "reviewer_status": span_row.reviewer_status,
                "verification": verification,
            }
            claim.verification = {**(claim.verification or {}), "evidence_contract": contract}
            span_row.verification = {
                "claim_status": claim.status,
                "evidence_category": claim.evidence_category,
                "checks": verification.get("verification", {}).get("checks", []),
                "eligibility": verification.get("eligibility", {}),
            }
            if claim.status == CandidateClaimStatus.REJECTED.value:
                span_row.reviewer_status = "pending"
            db.flush()

        result.staged.append(
            StagedClaim(
                claim_id=claim.id,
                span_id=span_row.id,
                claim_type=claim.claim_type,
                status=claim.status,
                review_status=claim.review_status,
                confidence=claim.confidence,
                quote=claim.extracted_text or "",
                xpath=span_row.xpath,
                section=span_row.section,
                unit_status=span_row.unit_status,
                normalized_value=span_row.normalized_value,
                normalized_unit=span_row.normalized_unit,
                reported_value=span_row.reported_value,
                reported_unit=span_row.reported_unit,
                flags=list(span_row.flags or []),
            )
        )

    if commit:
        db.commit()
    return result


def claim_evidence_spans(db: Session, claim_id: str) -> list[dict[str, Any]]:
    """Every evidence span recorded for one staged claim."""
    rows = list(
        db.scalars(
            select(LiteratureEvidenceSpan).where(
                LiteratureEvidenceSpan.candidate_claim_id == claim_id
            )
        )
    )
    return [span_to_dict(row) for row in rows]


def span_to_dict(row: LiteratureEvidenceSpan) -> dict[str, Any]:
    return {
        "span_id": row.id,
        "claim_id": row.candidate_claim_id,
        "publication_id": row.publication_id,
        "work_id": row.work_id,
        "publication_version": row.publication_version,
        "doi": row.doi,
        "pmid": row.pmid,
        "pmcid": row.pmcid,
        "source_provider": row.source_provider,
        "section": row.section,
        "xpath": row.xpath,
        "paragraph_index": row.paragraph_index,
        "page": row.page,
        "char_start": row.char_start,
        "char_end": row.char_end,
        "quote": row.quote,
        "quote_checksum": row.quote_checksum,
        "source_checksum": row.source_checksum,
        "span_status": row.span_status,
        "span_match": row.span_match,
        "span_similarity": row.span_similarity,
        "claim_type": row.claim_type,
        "substrate": row.substrate,
        "material_category": row.material_category,
        "endpoint": row.endpoint,
        "reported_value": row.reported_value,
        "reported_unit": row.reported_unit,
        "reported_text": row.reported_text,
        "normalized_value": row.normalized_value,
        "normalized_unit": row.normalized_unit,
        "unit_status": row.unit_status,
        "unit_reason": row.unit_reason,
        "mapped_target": row.mapped_target,
        "conditions": dict(row.conditions or {}),
        "assay_method": row.assay_method,
        "degradation_products": list(row.degradation_products or []),
        "protein_accession": row.protein_accession,
        "protein_mapping_status": row.protein_mapping_status,
        "extraction_method": row.extraction_method,
        "model_name": row.model_name,
        "prompt_version": row.prompt_version,
        "confidence": row.confidence,
        "confidence_components": dict(row.confidence_components or {}),
        "flags": list(row.flags or []),
        "verification": dict(row.verification or {}),
        "reviewer_status": row.reviewer_status,
    }


__all__ = [
    "RejectedClaim",
    "StagedClaim",
    "StagingResult",
    "claim_evidence_spans",
    "span_to_dict",
    "stage_candidates",
]
