"""Normalized SQLAlchemy models for the Enzyme-X research database.

Design goals (see docs/database-schema.md):

* PostgreSQL-ready: only portable column types (``JSON`` via
  :class:`sqlalchemy.JSON`), no SQLite-only constructs in the schema.
* Idempotent ingestion: strong external identifiers are unique-constrained
  (source + source record id, UniProt accession, DOI/PMID/PMCID, assay
  source record id, evidence dedup key).
* Provenance: every imported entity can link to ``data_provenance`` rows
  recording source, source record id, URL, retrieval time, transformation
  version, dataset version, and a content checksum. Raw payloads are kept
  in provenance rows, separate from normalized columns.
* Scientific integrity: oligomer-only flags, verification status, original
  measurement units, and missing values (NULL) are preserved. Nothing here
  silently overwrites a reported value; conflicting annotations are kept as
  ``annotation_conflicts`` rows for review.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base for all Enzyme-X models."""


class TimestampMixin:
    """Created/updated timestamps (timezone-aware UTC)."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class Organism(Base, TimestampMixin):
    __tablename__ = "organisms"
    __table_args__ = (
        UniqueConstraint("ncbi_taxonomy_id", name="uq_organism_taxid"),
        Index("ix_organism_scientific_name", "scientific_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    scientific_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    common_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ncbi_taxonomy_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    domain: Mapped[str | None] = mapped_column(String(100), nullable=True)
    kingdom: Mapped[str | None] = mapped_column(String(100), nullable=True)
    phylum: Mapped[str | None] = mapped_column(String(100), nullable=True)
    class_: Mapped[str | None] = mapped_column("class", String(100), nullable=True)
    order: Mapped[str | None] = mapped_column(String(100), nullable=True)
    family: Mapped[str | None] = mapped_column(String(100), nullable=True)
    genus: Mapped[str | None] = mapped_column(String(100), nullable=True)
    lineage: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    proteins: Mapped[list[Protein]] = relationship(back_populates="organism")


class Substrate(Base, TimestampMixin):
    __tablename__ = "substrates"
    __table_args__ = (UniqueConstraint("name", name="uq_substrate_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    abbreviation: Mapped[str | None] = mapped_column(String(50), nullable=True, index=True)
    material_category: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    polymer_classification: Mapped[str | None] = mapped_column(Text, nullable=True)
    chemical_classification: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    associations: Mapped[list[ProteinSubstrateAssociation]] = relationship(
        back_populates="substrate"
    )
    experiments: Mapped[list[Experiment]] = relationship(back_populates="substrate")


from sqlalchemy import Column, Table  # noqa: E402

ProteinPublicationTable = Table(
    "protein_publications",
    Base.metadata,
    Column(
        "protein_id", String(36), ForeignKey("proteins.id", ondelete="CASCADE"), primary_key=True
    ),
    Column(
        "publication_id",
        String(36),
        ForeignKey("publications.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("relationship_type", String(100), default="associated", nullable=False),
    Column("source", String(100), default="unknown", nullable=False),
)


class Protein(Base, TimestampMixin):
    __tablename__ = "proteins"
    __table_args__ = (
        UniqueConstraint("source", "source_id", name="uq_protein_source_id"),
        UniqueConstraint("uniprot_accession", name="uq_protein_uniprot_accession"),
        Index("ix_protein_sequence_md5", "sequence_md5"),
        Index("ix_protein_name", "name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    synonyms: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    sequence: Mapped[str | None] = mapped_column(Text, nullable=True)
    sequence_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sequence_md5: Mapped[str | None] = mapped_column(String(32), nullable=True)
    uniprot_accession: Mapped[str | None] = mapped_column(String(20), nullable=True)
    uniprot_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    accessions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    gene_names: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    ec_numbers: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    protein_family: Mapped[str | None] = mapped_column(Text, nullable=True)
    organism_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("organisms.id", ondelete="SET NULL"), nullable=True, index=True
    )
    strain_identifier: Mapped[str | None] = mapped_column(String(255), nullable=True)
    verified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    annotations: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    external_refs: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    first_discovered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    last_retrieved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    organism: Mapped[Organism | None] = relationship(back_populates="proteins")
    associations: Mapped[list[ProteinSubstrateAssociation]] = relationship(
        back_populates="protein", cascade="all, delete-orphan"
    )
    publications: Mapped[list[Publication]] = relationship(
        secondary=ProteinPublicationTable, back_populates="proteins"
    )
    experiments: Mapped[list[Experiment]] = relationship(
        back_populates="protein", cascade="all, delete-orphan"
    )
    evidence_claims: Mapped[list[EvidenceClaim]] = relationship(
        back_populates="protein", cascade="all, delete-orphan"
    )


class ProteinSubstrateAssociation(Base, TimestampMixin):
    __tablename__ = "protein_substrate_associations"
    __table_args__ = (
        UniqueConstraint("protein_id", "substrate_id", name="uq_protein_substrate"),
        Index("ix_psa_oligomer_only", "oligomer_only"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    substrate_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("substrates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    oligomer_only: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    verified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    evidence_type: Mapped[str] = mapped_column(String(50), default="curated", nullable=False)
    supporting_publication_dois: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    supporting_publications: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)

    protein: Mapped[Protein] = relationship(back_populates="associations")
    substrate: Mapped[Substrate] = relationship(back_populates="associations")


class Publication(Base, TimestampMixin):
    __tablename__ = "publications"
    __table_args__ = (
        UniqueConstraint("doi", name="uq_publication_doi"),
        UniqueConstraint("pmid", name="uq_publication_pmid"),
        UniqueConstraint("pmcid", name="uq_publication_pmcid"),
        Index("ix_publication_year", "publication_year"),
        Index("ix_publication_title", "title"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    doi: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    pmid: Mapped[str | None] = mapped_column(String(50), nullable=True, index=True)
    pmcid: Mapped[str | None] = mapped_column(String(50), nullable=True, index=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    authors: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    journal: Mapped[str | None] = mapped_column(String(512), nullable=True)
    publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    publication_date: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    full_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    publication_type: Mapped[str] = mapped_column(String(50), default="other", nullable=False)
    is_open_access: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    full_text_available: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    full_text_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    citation_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)

    proteins: Mapped[list[Protein]] = relationship(
        secondary=ProteinPublicationTable, back_populates="publications"
    )
    experiments: Mapped[list[Experiment]] = relationship(back_populates="publication")
    evidence_claims: Mapped[list[EvidenceClaim]] = relationship(back_populates="publication")


class Experiment(Base, TimestampMixin):
    __tablename__ = "experiments"
    __table_args__ = (
        UniqueConstraint("source", "source_record_id", name="uq_experiment_source_record"),
        Index("ix_experiment_endpoint", "endpoint"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    publication_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("publications.id", ondelete="SET NULL"), nullable=True, index=True
    )
    substrate_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("substrates.id", ondelete="SET NULL"), nullable=True, index=True
    )
    material_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    material_category: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    endpoint: Mapped[str] = mapped_column(String(255), nullable=False)
    # PAZy v4.2 measurement structure (additive migration, Phase 1).
    metric_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    analyte: Mapped[str | None] = mapped_column(String(255), nullable=True)
    qualifier: Mapped[str | None] = mapped_column(String(50), nullable=True)
    categorical_result: Mapped[str | None] = mapped_column(String(100), nullable=True)
    reported_result: Mapped[str | None] = mapped_column(Text, nullable=True)
    uncertainty_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    uncertainty_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    replicate_n: Mapped[int | None] = mapped_column(Integer, nullable=True)
    replicate_n_reported: Mapped[str | None] = mapped_column(String(100), nullable=True)
    value_is_digitized: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    reference_role: Mapped[str | None] = mapped_column(String(100), nullable=True)
    supporting_types: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    is_representative: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    representative_group: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # Original reported value/unit are preserved verbatim. Normalized fields
    # stay NULL unless an explicit documented conversion has been applied.
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    value_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    normalized_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    normalized_unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    enzyme_concentration_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    enzyme_concentration_unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    substrate_properties: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    assay_method: Mapped[str | None] = mapped_column(Text, nullable=True)
    conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    degradation_products: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    limitations: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_status: Mapped[str] = mapped_column(String(50), default="experimental", nullable=False)
    evidence_type: Mapped[str] = mapped_column(String(50), default="experimental", nullable=False)
    source_location: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_record_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    dataset_version: Mapped[str | None] = mapped_column(String(100), nullable=True)

    protein: Mapped[Protein] = relationship(back_populates="experiments")
    publication: Mapped[Publication | None] = relationship(back_populates="experiments")
    substrate: Mapped[Substrate | None] = relationship(back_populates="experiments")


class EvidenceClaim(Base, TimestampMixin):
    __tablename__ = "evidence_claims"
    __table_args__ = (
        UniqueConstraint("dedup_key", name="uq_evidence_dedup_key"),
        Index("ix_claim_review_status", "review_status"),
        Index("ix_claim_evidence_type", "evidence_type"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    dedup_key: Mapped[str] = mapped_column(String(64), nullable=False)
    protein_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=True, index=True
    )
    publication_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("publications.id", ondelete="SET NULL"), nullable=True, index=True
    )
    substrate_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("substrates.id", ondelete="SET NULL"), nullable=True, index=True
    )
    claim_type: Mapped[str] = mapped_column(
        String(100), default="substrate_activity", nullable=False
    )
    substrate_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    evidence_type: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    experimental_validation: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    content: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_location: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    extraction_method: Mapped[str] = mapped_column(
        String(50), default="deterministic", nullable=False
    )
    review_status: Mapped[str] = mapped_column(
        String(50), default="pending", nullable=False, index=True
    )
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_database: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_record_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    transformation_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    protein: Mapped[Protein | None] = relationship(back_populates="evidence_claims")
    publication: Mapped[Publication | None] = relationship(back_populates="evidence_claims")


class DataSource(Base, TimestampMixin):
    __tablename__ = "data_sources"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    base_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    api_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    last_successful_retrieval: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_failed_retrieval: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    status: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    source: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    operation: Mapped[str] = mapped_column(String(100), default="ingest", nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="running", nullable=False)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    records_retrieved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_updated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_skipped: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    errors: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    dataset_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    dataset_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)


class DataProvenance(Base):
    __tablename__ = "data_provenance"
    __table_args__ = (
        UniqueConstraint(
            "entity_type", "entity_id", "content_checksum", name="uq_provenance_entity_checksum"
        ),
        Index("ix_provenance_entity", "entity_type", "entity_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    source_record_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    transformation_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    dataset_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_payload: Mapped[Any | None] = mapped_column(JSON, nullable=True)


class ImportedDataset(Base, TimestampMixin):
    __tablename__ = "imported_datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    filename: Mapped[str | None] = mapped_column(String(512), nullable=True)
    version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    record_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    assay_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    downloaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    validation_report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    local_path: Mapped[str | None] = mapped_column(Text, nullable=True)


class AnnotationConflict(Base, TimestampMixin):
    """Conflicting external annotations kept for human review.

    Enzyme-X never silently overwrites scientific data: when an incoming
    record disagrees with a stored value (e.g. a different sequence for the
    same accession), the stored value is kept and the conflict is recorded.
    """

    __tablename__ = "annotation_conflicts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    field: Mapped[str] = mapped_column(String(100), nullable=False)
    existing_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    incoming_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="open", nullable=False, index=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)


__all__ = [
    "AnnotationConflict",
    "Base",
    "DataProvenance",
    "DataSource",
    "EvidenceClaim",
    "Experiment",
    "ImportedDataset",
    "IngestionRun",
    "Organism",
    "Protein",
    "ProteinPublicationTable",
    "ProteinSubstrateAssociation",
    "Publication",
    "Substrate",
]
