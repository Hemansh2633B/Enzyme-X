"""Literature-intelligence evidence spans (Milestone 4).

One row per staged claim candidate, holding the *evidence contract*: which
publication version, which exact location, which quote, which protein mapping
status, which reported value/unit and which normalised value/unit, which assay
and conditions, which extraction method/model/prompt, and which verification and
reviewer status.

The row is deliberately a child of ``candidate_claims``: nothing here is trusted
state. A claim only becomes an ``experiments`` or ``evidence_claims`` row through
the existing EGIR verification and approval path, and this table records what
that decision was based on.
"""

from __future__ import annotations

from sqlalchemy import JSON, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from enzyme_x.database.models import Base, _new_id


class LiteratureEvidenceSpan(Base):
    __tablename__ = "literature_evidence_spans"
    __table_args__ = (
        Index("ix_lit_span_claim", "candidate_claim_id"),
        Index("ix_lit_span_work", "work_id"),
        Index("ix_lit_span_status", "span_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    candidate_claim_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("candidate_claims.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    publication_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("publications.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # -- which work and which version ---------------------------------------
    work_id: Mapped[str] = mapped_column(String(120), nullable=False)
    publication_version: Mapped[str | None] = mapped_column(String(120), nullable=True)
    doi: Mapped[str | None] = mapped_column(String(255), nullable=True)
    pmid: Mapped[str | None] = mapped_column(String(50), nullable=True)
    pmcid: Mapped[str | None] = mapped_column(String(50), nullable=True)
    source_provider: Mapped[str | None] = mapped_column(String(50), nullable=True)

    # -- exact location ------------------------------------------------------
    section: Mapped[str | None] = mapped_column(String(255), nullable=True)
    xpath: Mapped[str | None] = mapped_column(String(500), nullable=True)
    paragraph_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    quote_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    span_status: Mapped[str] = mapped_column(String(30), default="unverified", nullable=False)
    span_match: Mapped[str | None] = mapped_column(String(30), nullable=True)
    span_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    span_verification: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    # -- claim content -------------------------------------------------------
    claim_type: Mapped[str] = mapped_column(
        String(100), default="substrate_activity", nullable=False
    )
    substrate: Mapped[str | None] = mapped_column(String(255), nullable=True)
    material_category: Mapped[str | None] = mapped_column(String(50), nullable=True)
    endpoint: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reported_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    reported_unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    reported_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    normalized_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    normalized_unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    unit_status: Mapped[str] = mapped_column(String(50), default="not_applicable", nullable=False)
    unit_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    mapped_target: Mapped[str | None] = mapped_column(String(100), nullable=True)
    conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    assay_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    degradation_products: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    # -- protein mapping -----------------------------------------------------
    protein_accession: Mapped[str | None] = mapped_column(String(50), nullable=True)
    protein_mapping_status: Mapped[str] = mapped_column(
        String(50), default="unmapped", nullable=False
    )

    # -- extraction provenance ----------------------------------------------
    extraction_method: Mapped[str] = mapped_column(
        String(50), default="deterministic", nullable=False
    )
    model_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_components: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    flags: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    verification: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    reviewer_status: Mapped[str] = mapped_column(
        String(50), default="pending", nullable=False, index=True
    )


__all__ = ["LiteratureEvidenceSpan"]
