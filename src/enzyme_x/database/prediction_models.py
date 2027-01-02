"""Phase 3 prediction / regression tables.

Design invariants:
- Immutable history: training runs and registered models are never mutated
  except for lifecycle status transitions (candidate → champion → archived).
  Poor results are retained, never deleted or overwritten.
- Large arrays (embeddings, fitted pipelines, plots) stay in versioned
  artifacts under ``derived/prediction/``; the DB stores relative paths,
  SHA-256 checksums, and JSON summaries/manifests only.
- Original Phase 1 measurements are never modified; normalized values live
  on dataset observations produced by the Phase 3 dataset engine.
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

from enzyme_x.database.models import Base, _new_id, _utcnow


class PredictionTarget(Base):
    """One precisely defined modelled property (mirror of the code registry)."""

    __tablename__ = "prediction_targets"
    __table_args__ = (UniqueConstraint("target_key", name="uq_pred_target_key"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    target_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    dimension: Mapped[str] = mapped_column(String(100), nullable=False)
    canonical_unit: Mapped[str] = mapped_column(String(50), nullable=False)
    definition: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class PredictionDataset(Base):
    """An immutable, versioned modelling dataset for one target."""

    __tablename__ = "prediction_datasets"
    __table_args__ = (
        UniqueConstraint("target_key", "version", name="uq_pred_dataset_version"),
        Index("ix_pred_dataset_target", "target_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    target_key: Mapped[str] = mapped_column(
        String(100),
        ForeignKey("prediction_targets.target_key", ondelete="CASCADE"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(50), default="building", nullable=False
    )  # building | ready | not_eligible
    aggregation_method: Mapped[str] = mapped_column(String(50), default="median", nullable=False)
    embedding_model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    observation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    raw_experiment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    protein_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    publication_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cluster_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    embedding_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    simulation_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    eligibility: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    manifest: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    observations: Mapped[list[DatasetObservation]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    target: Mapped[PredictionTarget | None] = relationship()


class DatasetObservation(Base):
    """One aggregated modelling row (replicates already grouped)."""

    __tablename__ = "dataset_observations"
    __table_args__ = (
        Index("ix_obs_dataset", "dataset_id"),
        Index("ix_obs_protein", "protein_id"),
        Index("ix_obs_cluster", "cluster_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("prediction_datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    protein_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("proteins.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    protein_accession: Mapped[str | None] = mapped_column(String(100), nullable=True)
    publication_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("publications.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    sequence_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cluster_key: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    replicate_group_key: Mapped[str] = mapped_column(String(64), nullable=False)
    endpoint_raw: Mapped[str | None] = mapped_column(String(255), nullable=True)
    value_raw: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit_raw: Mapped[str | None] = mapped_column(String(100), nullable=True)
    value_normalized: Mapped[float] = mapped_column(Float, nullable=False)
    unit_canonical: Mapped[str] = mapped_column(String(50), nullable=False)
    conversion_method: Mapped[str | None] = mapped_column(String(100), nullable=True)
    aggregation: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    descriptors: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    structure_features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    # Canonical Phase 3 simulation block.  Empty dictionaries on pre-WP1 rows
    # intentionally assemble as all-missing; they are never backfilled here.
    simulation_features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    has_embedding: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    dataset: Mapped[PredictionDataset] = relationship(back_populates="observations")


class TrainingRun(Base):
    """One reproducible training/evaluation run. Rows are never deleted."""

    __tablename__ = "training_runs"
    __table_args__ = (
        UniqueConstraint("run_key", name="uq_training_run_key"),
        Index("ix_run_target", "target_key"),
        Index("ix_run_dataset", "dataset_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    run_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("prediction_datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_key: Mapped[str] = mapped_column(String(100), nullable=False)
    feature_config_id: Mapped[str] = mapped_column(String(100), nullable=False)
    split_strategy: Mapped[str] = mapped_column(String(50), nullable=False)
    target_transform: Mapped[str] = mapped_column(String(50), default="identity", nullable=False)
    status: Mapped[str] = mapped_column(
        String(50), default="completed", nullable=False
    )  # completed | failed | not_eligible
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    hyperparameters: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    n_neighbors: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    cv_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    split_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    locked_test_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    uncertainty_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class RegisteredModel(Base):
    """A promoted training-run artifact with lifecycle status.

    Champion transitions archive (never delete) the previous champion, so
    the full lineage remains auditable.
    """

    __tablename__ = "registered_models"
    __table_args__ = (
        UniqueConstraint("model_key", name="uq_registered_model_key"),
        Index("ix_regmodel_target_status", "target_key", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    model_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("training_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(50), default="candidate", nullable=False
    )  # candidate | champion | archived | deprecated
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    manifest: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class PredictionLog(Base):
    """Audit trail of served predictions (never used as training labels)."""

    __tablename__ = "prediction_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    model_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("registered_models.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    target_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    protein_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    prediction: Mapped[float] = mapped_column(Float, nullable=False)
    interval_lower: Mapped[float | None] = mapped_column(Float, nullable=True)
    interval_upper: Mapped[float | None] = mapped_column(Float, nullable=True)
    domain_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
