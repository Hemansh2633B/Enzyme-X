"""Phase 5+6 tables: knowledge-graph projection, active learning, imports.

The relational Phase 1-4 tables remain authoritative. Graph nodes/edges are
a *projection* rebuilt/incrementally synced from them (every edge carries
provenance: evidence status, source database/record, review status). Active
-learning candidates/runs are recommendations for human research prioritisation
— never experimental labels. Evidence imports stage incoming records with
explicit statuses; only validated + human-approved records are promoted to
Phase 1 `experiments`.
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
from sqlalchemy.orm import Mapped, mapped_column

from enzyme_x.database.models import Base, _new_id, _utcnow


class GraphNode(Base):
    __tablename__ = "graph_nodes"
    __table_args__ = (
        UniqueConstraint("node_key", name="uq_graph_node_key"),
        Index("ix_graph_node_type", "entity_type"),
        Index("ix_graph_node_source", "source_entity_type", "source_entity_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    node_key: Mapped[str] = mapped_column(String(512), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(60), nullable=False)
    source_entity_type: Mapped[str] = mapped_column(String(60), nullable=False)
    source_entity_id: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(512), nullable=True)
    external_ids: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    graph_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class GraphEdge(Base):
    __tablename__ = "graph_edges"
    __table_args__ = (
        UniqueConstraint(
            "source_node_id",
            "target_node_id",
            "relationship_type",
            "source_record_id",
            name="uq_graph_edge_identity",
        ),
        Index("ix_graph_edge_type", "relationship_type"),
        Index("ix_graph_edge_target", "target_node_id"),
        Index("ix_graph_edge_evidence", "evidence_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    source_node_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("graph_nodes.id", ondelete="CASCADE"), nullable=False
    )
    target_node_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("graph_nodes.id", ondelete="CASCADE"), nullable=False
    )
    relationship_type: Mapped[str] = mapped_column(String(80), nullable=False)
    evidence_status: Mapped[str] = mapped_column(String(30), default="direct", nullable=False)
    source_database: Mapped[str] = mapped_column(String(100), default="unknown", nullable=False)
    source_record_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    evidence_ref: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    review_status: Mapped[str] = mapped_column(String(30), default="recorded", nullable=False)
    graph_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class GraphSynchronization(Base):
    __tablename__ = "graph_synchronizations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    graph_version: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String(30), default="incremental", nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="running", nullable=False)
    nodes_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    nodes_updated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    nodes_removed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    edges_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    edges_updated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    edges_removed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    errors: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class GraphVisualizationPreset(Base):
    __tablename__ = "graph_visualization_presets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    center_node_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    entity_types: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    relationship_types: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class AcquisitionRun(Base):
    __tablename__ = "acquisition_runs"
    __table_args__ = (Index("ix_acq_run_target", "target_key"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    target_key: Mapped[str] = mapped_column(String(100), nullable=False)
    strategy: Mapped[str] = mapped_column(String(50), nullable=False)
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    pool_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    result_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    candidate_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    selected_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class ActiveLearningCandidate(Base):
    __tablename__ = "active_learning_candidates"
    __table_args__ = (
        Index("ix_alc_run_rank", "run_id", "rank"),
        Index("ix_alc_protein", "protein_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("acquisition_runs.id", ondelete="CASCADE"), nullable=False
    )
    protein_id: Mapped[str] = mapped_column(String(36), nullable=False)
    target_key: Mapped[str | None] = mapped_column(String(100), nullable=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    selected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    prediction: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_unit: Mapped[str | None] = mapped_column(String(50), nullable=True)
    uncertainty: Mapped[float | None] = mapped_column(Float, nullable=True)
    domain_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    components: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_status: Mapped[str] = mapped_column(
        String(80), default="uncharacterized", nullable=False
    )
    review_status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    graph_context: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class ActiveLearningReview(Base):
    __tablename__ = "active_learning_reviews"
    __table_args__ = (Index("ix_al_review_candidate", "candidate_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    candidate_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("active_learning_candidates.id", ondelete="CASCADE"), nullable=False
    )
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(100), nullable=False, default="local-reviewer")
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class EvidenceImport(Base):
    __tablename__ = "evidence_imports"
    __table_args__ = (Index("ix_evidence_import_status", "status"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    stored_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    license: Mapped[str | None] = mapped_column(String(255), nullable=True)
    doi: Mapped[str | None] = mapped_column(String(255), nullable=True)
    dataset_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    file_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    importer_version: Mapped[str] = mapped_column(String(50), default="1.0.0", nullable=False)
    format: Mapped[str] = mapped_column(String(20), nullable=False)
    schema_mapping: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    detected_fields: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="imported", nullable=False)
    report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class EvidenceImportRecord(Base):
    __tablename__ = "evidence_import_records"
    __table_args__ = (
        Index("ix_eir_import_status", "import_id", "status"),
        Index("ix_eir_protein", "protein_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    import_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evidence_imports.id", ondelete="CASCADE"), nullable=False
    )
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    mapped: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    protein_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    substrate_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    publication_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="pending_validation", nullable=False)
    issues: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    review_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class DatasetVersionChange(Base):
    __tablename__ = "dataset_version_changes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    target_key: Mapped[str] = mapped_column(String(100), nullable=False)
    previous_dataset_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    new_dataset_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    import_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    added_experiment_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    removed_experiment_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    modified_records: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    approval_status: Mapped[str] = mapped_column(String(30), default="proposed", nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class AcquisitionEvaluation(Base):
    """Persisted retrospective-simulation result (Sprint 6 §27).

    One row per (benchmark run, strategy, seed). ``curve`` holds the
    per-round learning-curve metrics measured on the independent
    evaluation partition; ``metrics`` holds aggregated curve stats.
    Hidden labels are never stored here — only their (revealed during
    simulation) aggregate effects, which is the simulation output.
    """

    __tablename__ = "acquisition_evaluations"
    __table_args__ = (Index("ix_acq_eval_target_strategy", "target_key", "strategy"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    benchmark_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_key: Mapped[str] = mapped_column(String(100), nullable=False)
    strategy: Mapped[str] = mapped_column(String(50), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="completed", nullable=False)
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    curve: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    evidence_class: Mapped[str] = mapped_column(String(50), default="simulation", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
