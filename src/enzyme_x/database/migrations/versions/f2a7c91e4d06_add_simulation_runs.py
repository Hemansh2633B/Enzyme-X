"""add simulation run provenance schema

Revision ID: f2a7c91e4d06
Revises: 8b41f2c9d7ae
Create Date: 2027-01-01

Adds simulation_runs with computational_prediction enforced at the database
level.  Large coordinate/trajectory files remain artifacts on disk.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f2a7c91e4d06"
down_revision: str | None = "8b41f2c9d7ae"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "simulation_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=True),
        sa.Column("structure_id", sa.String(length=36), nullable=True),
        sa.Column("engine", sa.String(length=50), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("structure_hash", sa.String(length=64), nullable=True),
        sa.Column("ligand_hash", sa.String(length=64), nullable=True),
        sa.Column("cache_key", sa.String(length=64), nullable=False),
        sa.Column("versions", sa.JSON(), nullable=False),
        sa.Column("artifacts", sa.JSON(), nullable=False),
        sa.Column("artifact_checksums", sa.JSON(), nullable=False),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.Column("feature_availability", sa.JSON(), nullable=False),
        sa.Column("feature_masks", sa.JSON(), nullable=False),
        sa.Column("feature_schema_version", sa.String(length=80), nullable=True),
        sa.Column("runtime_metrics", sa.JSON(), nullable=False),
        sa.Column("wall_clock_seconds", sa.Float(), nullable=True),
        sa.Column("record_type", sa.String(length=50), nullable=False),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["structure_id"], ["protein_structures.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "record_type = 'computational_prediction'",
            name="ck_simulation_runs_computational_prediction",
        ),
    )
    op.create_index("ix_simulation_runs_protein", "simulation_runs", ["protein_id"])
    op.create_index("ix_simulation_runs_structure", "simulation_runs", ["structure_id"])
    op.create_index("ix_simulation_runs_engine_status", "simulation_runs", ["engine", "status"])
    op.create_index("ix_simulation_runs_cache_key", "simulation_runs", ["cache_key"])
    op.create_table(
        "simulation_feature_sets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=False),
        sa.Column("sequence_sha256", sa.String(length=64), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("feature_schema_version", sa.String(length=80), nullable=False),
        sa.Column("category", sa.String(length=100), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=True),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=True),
        sa.Column("descriptor_count", sa.Integer(), nullable=False),
        sa.Column("extraction_software_version", sa.String(length=100), nullable=True),
        sa.Column("record_type", sa.String(length=50), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["simulation_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", name="uq_simulation_feature_run"),
        sa.CheckConstraint(
            "record_type = 'computational_prediction'",
            name="ck_simulation_feature_computational_prediction",
        ),
    )
    op.create_index("ix_simulation_feature_protein", "simulation_feature_sets", ["protein_id"])
    op.create_index(
        "ix_simulation_feature_sequence", "simulation_feature_sets", ["sequence_sha256"]
    )


def downgrade() -> None:
    op.drop_index("ix_simulation_feature_sequence", table_name="simulation_feature_sets")
    op.drop_index("ix_simulation_feature_protein", table_name="simulation_feature_sets")
    op.drop_table("simulation_feature_sets")
    op.drop_index("ix_simulation_runs_cache_key", table_name="simulation_runs")
    op.drop_index("ix_simulation_runs_engine_status", table_name="simulation_runs")
    op.drop_index("ix_simulation_runs_structure", table_name="simulation_runs")
    op.drop_index("ix_simulation_runs_protein", table_name="simulation_runs")
    op.drop_table("simulation_runs")
