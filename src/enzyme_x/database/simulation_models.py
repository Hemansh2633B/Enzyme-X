"""Persistence for protein simulation runs.

Simulation rows are computational predictions, never experimental labels.  The
JSON columns retain configuration, versions, artifact checksums, feature
availability and runtime metrics without putting large trajectories in SQLite.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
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

from enzyme_x.database.models import Base, TimestampMixin, _new_id


class SimulationRun(Base, TimestampMixin):
    __tablename__ = "simulation_runs"
    __table_args__ = (
        Index("ix_simulation_runs_protein", "protein_id"),
        Index("ix_simulation_runs_structure", "structure_id"),
        Index("ix_simulation_runs_engine_status", "engine", "status"),
        Index("ix_simulation_runs_cache_key", "cache_key"),
        CheckConstraint(
            "record_type = 'computational_prediction'",
            name="ck_simulation_runs_computational_prediction",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=True
    )
    structure_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("protein_structures.id", ondelete="SET NULL"), nullable=True
    )
    engine: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    config: Mapped[dict] = mapped_column("config", JSON, default=dict, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    structure_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ligand_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False)
    versions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    artifacts: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    artifact_checksums: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    ensemble: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_availability: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_masks: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_schema_version: Mapped[str | None] = mapped_column(String(80), nullable=True)
    runtime_metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    wall_clock_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    record_type: Mapped[str] = mapped_column(
        String(50), default="computational_prediction", nullable=False
    )
    provenance: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SimulationFeatureSet(Base, TimestampMixin):
    """Versioned mechanistic features; one record per simulation run.

    The general ``protein_feature_sets`` table is intentionally not reused:
    its uniqueness key would collapse successive simulation runs.  Runless
    CLI extractions get a fresh row because ``run_id`` is nullable.
    """

    __tablename__ = "simulation_feature_sets"
    __table_args__ = (
        UniqueConstraint("run_id", name="uq_simulation_feature_run"),
        Index("ix_simulation_feature_protein", "protein_id"),
        Index("ix_simulation_feature_sequence", "sequence_sha256"),
        CheckConstraint(
            "record_type = 'computational_prediction'",
            name="ck_simulation_feature_computational_prediction",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    protein_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("proteins.id", ondelete="CASCADE"), nullable=False
    )
    sequence_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("simulation_runs.id", ondelete="CASCADE"), nullable=True
    )
    feature_schema_version: Mapped[str] = mapped_column(String(80), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    config_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    descriptor_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    extraction_software_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    record_type: Mapped[str] = mapped_column(
        String(50), default="computational_prediction", nullable=False
    )
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)


__all__ = ["SimulationFeatureSet", "SimulationRun"]
