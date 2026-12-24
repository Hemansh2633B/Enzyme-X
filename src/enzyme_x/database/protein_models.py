"""Phase 2 protein-intelligence tables.

Separate module (same SQLAlchemy ``Base`` and session layer) so Phase 1
models remain untouched. Embeddings are versioned and never overwritten
when a model/config changes: identity is the content-addressed
``cache_key``. Large arrays live in binary artifacts on disk; the database
stores relative paths, checksums, and provenance metadata only.
"""

from __future__ import annotations

from datetime import datetime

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
from sqlalchemy.orm import Mapped, mapped_column, relationship

from enzyme_x.database.models import Base, Protein, _new_id, _utcnow


class SequenceAnalysis(Base):
    __tablename__ = "sequence_analyses"
    __table_args__ = (
        UniqueConstraint(
            "protein_id", "sequence_sha256", "analysis_version", name="uq_seq_analysis"
        ),
        Index("ix_seq_analysis_sha", "sequence_sha256"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    sequence_md5_phase1: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    is_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sequence_length: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    validation_report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    analysis_version: Mapped[str] = mapped_column(String(50), nullable=False)
    software_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    protein: Mapped[Protein] = relationship()


class ProteinFeatureSet(Base):
    __tablename__ = "protein_feature_sets"
    __table_args__ = (
        UniqueConstraint(
            "protein_id",
            "sequence_sha256",
            "feature_schema_version",
            "category",
            name="uq_feature_set",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_schema_version: Mapped[str] = mapped_column(String(50), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    descriptor_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    extraction_software_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    protein: Mapped[Protein] = relationship()


class ProteinEmbedding(Base):
    __tablename__ = "protein_embeddings"
    __table_args__ = (
        UniqueConstraint("cache_key", name="uq_embedding_cache_key"),
        Index("ix_embedding_sha", "sequence_sha256"),
        Index("ix_embedding_model", "model_name", "model_revision"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_id: Mapped[str] = mapped_column(String(255), nullable=False)
    model_revision: Mapped[str | None] = mapped_column(String(255), nullable=True)
    tokenizer_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    tokenizer_revision: Mapped[str | None] = mapped_column(String(255), nullable=True)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    layer_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pooling: Mapped[str] = mapped_column(String(50), default="mean", nullable=False)
    model_type: Mapped[str] = mapped_column(
        String(100), default="protein_language_model", nullable=False
    )
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    residue_artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    dtype: Mapped[str | None] = mapped_column(String(50), nullable=True)
    device: Mapped[str | None] = mapped_column(String(100), nullable=True)
    is_chunked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    windowing: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    model_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    configuration: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    protein: Mapped[Protein] = relationship()


class ProteinStructure(Base):
    __tablename__ = "protein_structures"
    __table_args__ = (
        UniqueConstraint("source", "external_id", "model_version", name="uq_protein_structure"),
        Index("ix_structure_protein", "protein_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False, index=True
    )
    external_id: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    classification: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    experimental_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    resolution: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    chains: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    coordinate_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    coordinate_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coordinate_format: Mapped[str | None] = mapped_column(String(50), nullable=True)
    pae_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    plddt_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    sequence_mapping_status: Mapped[str] = mapped_column(
        String(100), default="not_analyzed", nullable=False
    )
    coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    experimental_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    confidence_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    protein: Mapped[Protein] = relationship()
    analyses: Mapped[list[StructureAnalysis]] = relationship(
        back_populates="structure", cascade="all, delete-orphan"
    )


class StructureAnalysis(Base):
    __tablename__ = "structure_analyses"
    __table_args__ = (
        UniqueConstraint(
            "structure_id", "analysis_version", "chain_id", name="uq_structure_analysis"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    structure_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("protein_structures.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    analysis_version: Mapped[str] = mapped_column(String(50), nullable=False)
    software_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    chain_id: Mapped[str | None] = mapped_column(String(50), nullable=True)
    resolved_residue_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    missing_residues: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    sequence_length: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    identical_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    atom_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    residue_mapping: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    confidence_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    confidence_kind: Mapped[str | None] = mapped_column(String(50), nullable=True)
    feature_artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    structure: Mapped[ProteinStructure] = relationship(back_populates="analyses")


class ModelExecution(Base):
    __tablename__ = "model_executions"
    __table_args__ = (Index("ix_model_execution_status", "status"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    model_revision: Mapped[str | None] = mapped_column(String(255), nullable=True)
    device: Mapped[str | None] = mapped_column(String(100), nullable=True)
    dtype: Mapped[str | None] = mapped_column(String(50), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="queued", nullable=False)
    input_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    configuration: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    log: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    software_versions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


__all__ = [
    "ModelExecution",
    "ProteinEmbedding",
    "ProteinFeatureSet",
    "ProteinStructure",
    "SequenceAnalysis",
    "StructureAnalysis",
]
