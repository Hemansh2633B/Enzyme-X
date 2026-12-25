"""add protein intelligence schema (Phase 2)

Revision ID: b9311f03f31b
Revises: 0b2f95072714
Create Date: 2026-12-24

Adds sequence_analyses, protein_feature_sets, protein_embeddings,
protein_structures, structure_analyses and model_executions.
Large arrays stay in derived artifacts on disk; only relative paths,
checksums and provenance metadata are stored here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op

revision: str = "b9311f03f31b"
down_revision: str | None = "0b2f95072714"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "sequence_analyses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=False),
        sa.Column("sequence_sha256", sa.String(length=64), nullable=False),
        sa.Column("sequence_md5_phase1", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("is_valid", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("sequence_length", sa.Integer(), nullable=False),
        sa.Column("validation_report", sa.JSON(), nullable=False),
        sa.Column("analysis_version", sa.String(length=50), nullable=False),
        sa.Column("software_version", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "protein_id", "sequence_sha256", "analysis_version", name="uq_seq_analysis"
        ),
    )
    op.create_index("ix_sequence_analyses_protein_id", "sequence_analyses", ["protein_id"])
    op.create_index("ix_seq_analysis_sha", "sequence_analyses", ["sequence_sha256"])

    op.create_table(
        "protein_feature_sets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=False),
        sa.Column("sequence_sha256", sa.String(length=64), nullable=False),
        sa.Column("feature_schema_version", sa.String(length=50), nullable=False),
        sa.Column("category", sa.String(length=100), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=True),
        sa.Column("descriptor_count", sa.Integer(), nullable=False),
        sa.Column("extraction_software_version", sa.String(length=100), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "protein_id",
            "sequence_sha256",
            "feature_schema_version",
            "category",
            name="uq_feature_set",
        ),
    )
    op.create_index("ix_protein_feature_sets_protein_id", "protein_feature_sets", ["protein_id"])

    op.create_table(
        "protein_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=False),
        sa.Column("sequence_sha256", sa.String(length=64), nullable=False),
        sa.Column("cache_key", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("model_id", sa.String(length=255), nullable=False),
        sa.Column("model_revision", sa.String(length=255), nullable=True),
        sa.Column("tokenizer_id", sa.String(length=255), nullable=True),
        sa.Column("tokenizer_revision", sa.String(length=255), nullable=True),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("layer_index", sa.Integer(), nullable=True),
        sa.Column("pooling", sa.String(length=50), nullable=False),
        sa.Column("model_type", sa.String(length=100), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=False),
        sa.Column("residue_artifact_path", sa.Text(), nullable=True),
        sa.Column("dtype", sa.String(length=50), nullable=True),
        sa.Column("device", sa.String(length=100), nullable=True),
        sa.Column("is_chunked", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("windowing", sa.JSON(), nullable=False),
        sa.Column("model_metadata", sa.JSON(), nullable=False),
        sa.Column("configuration", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cache_key", name="uq_embedding_cache_key"),
    )
    op.create_index("ix_protein_embeddings_protein_id", "protein_embeddings", ["protein_id"])
    op.create_index("ix_embedding_sha", "protein_embeddings", ["sequence_sha256"])
    op.create_index("ix_embedding_model", "protein_embeddings", ["model_name", "model_revision"])

    op.create_table(
        "protein_structures",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("protein_id", sa.String(length=36), nullable=False),
        sa.Column("external_id", sa.String(length=255), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("classification", sa.String(length=50), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("experimental_method", sa.String(length=255), nullable=True),
        sa.Column("resolution", sa.Float(), nullable=True),
        sa.Column("model_version", sa.String(length=100), nullable=True),
        sa.Column("chains", sa.JSON(), nullable=False),
        sa.Column("coordinate_path", sa.Text(), nullable=True),
        sa.Column("coordinate_checksum", sa.String(length=64), nullable=True),
        sa.Column("coordinate_format", sa.String(length=50), nullable=True),
        sa.Column("pae_path", sa.Text(), nullable=True),
        sa.Column("plddt_path", sa.Text(), nullable=True),
        sa.Column("sequence_mapping_status", sa.String(length=100), nullable=False),
        sa.Column("coverage", sa.Float(), nullable=True),
        sa.Column("experimental_metadata", sa.JSON(), nullable=False),
        sa.Column("confidence_metadata", sa.JSON(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["protein_id"], ["proteins.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source", "external_id", "model_version", name="uq_protein_structure"),
    )
    op.create_index("ix_structure_protein", "protein_structures", ["protein_id"])
    op.create_index("ix_protein_structures_protein_id", "protein_structures", ["protein_id"])

    op.create_table(
        "structure_analyses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("structure_id", sa.String(length=36), nullable=False),
        sa.Column("analysis_version", sa.String(length=50), nullable=False),
        sa.Column("software_version", sa.String(length=100), nullable=True),
        sa.Column("chain_id", sa.String(length=50), nullable=True),
        sa.Column("resolved_residue_count", sa.Integer(), nullable=False),
        sa.Column("missing_residues", sa.JSON(), nullable=False),
        sa.Column("sequence_length", sa.Integer(), nullable=False),
        sa.Column("coverage", sa.Float(), nullable=True),
        sa.Column("identical_coverage", sa.Float(), nullable=True),
        sa.Column("atom_count", sa.Integer(), nullable=False),
        sa.Column("residue_mapping", sa.JSON(), nullable=False),
        sa.Column("confidence_summary", sa.JSON(), nullable=False),
        sa.Column("confidence_kind", sa.String(length=50), nullable=True),
        sa.Column("feature_artifact_path", sa.Text(), nullable=True),
        sa.Column("summary", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["structure_id"], ["protein_structures.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "structure_id", "analysis_version", "chain_id", name="uq_structure_analysis"
        ),
    )
    op.create_index("ix_structure_analyses_structure_id", "structure_analyses", ["structure_id"])

    op.create_table(
        "model_executions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("model_id", sa.String(length=255), nullable=True),
        sa.Column("model_revision", sa.String(length=255), nullable=True),
        sa.Column("device", sa.String(length=100), nullable=True),
        sa.Column("dtype", sa.String(length=50), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("input_count", sa.Integer(), nullable=False),
        sa.Column("success_count", sa.Integer(), nullable=False),
        sa.Column("failed_count", sa.Integer(), nullable=False),
        sa.Column("configuration", sa.JSON(), nullable=False),
        sa.Column("log", sa.JSON(), nullable=False),
        sa.Column("software_versions", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_execution_status", "model_executions", ["status"])


def downgrade() -> None:
    op.drop_index("ix_model_execution_status", table_name="model_executions")
    op.drop_table("model_executions")
    op.drop_index("ix_structure_analyses_structure_id", table_name="structure_analyses")
    op.drop_table("structure_analyses")
    op.drop_index("ix_protein_structures_protein_id", table_name="protein_structures")
    op.drop_index("ix_structure_protein", table_name="protein_structures")
    op.drop_table("protein_structures")
    op.drop_index("ix_embedding_model", table_name="protein_embeddings")
    op.drop_index("ix_embedding_sha", table_name="protein_embeddings")
    op.drop_index("ix_protein_embeddings_protein_id", table_name="protein_embeddings")
    op.drop_table("protein_embeddings")
    op.drop_index("ix_protein_feature_sets_protein_id", table_name="protein_feature_sets")
    op.drop_table("protein_feature_sets")
    op.drop_index("ix_seq_analysis_sha", table_name="sequence_analyses")
    op.drop_index("ix_sequence_analyses_protein_id", table_name="sequence_analyses")
    op.drop_table("sequence_analyses")
