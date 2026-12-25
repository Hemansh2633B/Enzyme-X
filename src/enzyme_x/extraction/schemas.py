"""Extraction-layer schemas and claim deduplication."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from enzyme_x.core.identifiers import content_checksum
from enzyme_x.core.schemas import EvidenceClaimRecord, NormalizedModel, SourceLocation


class ExtractedClaim(NormalizedModel):
    """One extracted, traceable scientific claim (pre-review).

    Mirrors the prompt §6 example: claim id, protein, claim type, substrate,
    evidence type, publication, source location, extraction method, review
    status, and experimental-validation flag kept explicit.
    """

    claim_id: str | None = None
    protein_id: str | None = None
    protein_source_id: str | None = None
    protein_uniprot_accession: str | None = None
    publication_id: str | None = None
    publication_doi: str | None = None
    claim_type: str = "substrate_activity"
    substrate: str | None = None
    evidence_type: str = "unknown"
    content: dict[str, Any] = Field(default_factory=dict)
    extracted_text: str | None = None
    confidence: float | None = None
    source_location: SourceLocation = Field(default_factory=SourceLocation)
    extraction_method: str = "deterministic"
    review_status: str = "pending"
    experimental_validation: bool = False
    source_database: str = "unknown"
    source_record_id: str | None = None
    source_url: str | None = None

    def to_record(self) -> EvidenceClaimRecord:
        from enzyme_x.core.enums import ClaimType, EvidenceType, ExtractionMethod, ReviewStatus

        return EvidenceClaimRecord(
            claim_id=self.claim_id,
            protein_source_id=self.protein_source_id,
            protein_uniprot_accession=self.protein_uniprot_accession,
            publication_doi=self.publication_doi,
            claim_type=ClaimType(self.claim_type)
            if self.claim_type in {m.value for m in ClaimType}
            else ClaimType.SUBSTRATE_ACTIVITY,
            substrate=self.substrate,
            evidence_type=EvidenceType.from_label(self.evidence_type),
            experimental_validation=self.experimental_validation,
            content=self.content,
            extracted_text=self.extracted_text,
            confidence=self.confidence,
            source_location=self.source_location,
            extraction_method=ExtractionMethod(self.extraction_method)
            if self.extraction_method in {m.value for m in ExtractionMethod}
            else ExtractionMethod.DETERMINISTIC,
            review_status=ReviewStatus.from_label(self.review_status),
            source_database=self.source_database,
            source_record_id=self.source_record_id,
            source_url=self.source_url,
        )


def evidence_dedup_key(
    *,
    protein_id: Any = None,
    publication_id: Any = None,
    claim_type: Any = None,
    content: dict[str, Any] | None = None,
    extracted_text: str | None = None,
) -> str:
    """Stable dedup key so re-extraction/re-ingestion creates no duplicates."""
    payload = {
        "protein": str(protein_id) if protein_id is not None else None,
        "publication": str(publication_id) if publication_id is not None else None,
        "claim_type": str(getattr(claim_type, "value", claim_type)),
        "content": content or {},
        "extracted_text": (extracted_text or "").strip()[:2000],
    }
    return content_checksum(payload)
