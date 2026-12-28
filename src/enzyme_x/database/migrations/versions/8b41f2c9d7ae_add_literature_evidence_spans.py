"""add literature evidence spans (Milestone 4)

One table, ``literature_evidence_spans``: the evidence contract behind every
staged literature claim (publication version, xpath/section/paragraph, quote and
checksums, protein mapping status, reported and normalised values, unit
governance outcome, extraction method/model/prompt, verification and reviewer
status). It references ``candidate_claims`` and ``publications``; it never
creates or alters scientific tables.

Revision ID: 8b41f2c9d7ae
Revises: 3f9c1d7a52be
Create Date: 2026-12-28 10:15:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "8b41f2c9d7ae"
down_revision: str | None = "3f9c1d7a52be"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "literature_evidence_spans",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("candidate_claim_id", sa.String(length=36), nullable=True),
        sa.Column("publication_id", sa.String(length=36), nullable=True),
        sa.Column("work_id", sa.String(length=120), nullable=False),
        sa.Column("publication_version", sa.String(length=120), nullable=True),
        sa.Column("doi", sa.String(length=255), nullable=True),
        sa.Column("pmid", sa.String(length=50), nullable=True),
        sa.Column("pmcid", sa.String(length=50), nullable=True),
        sa.Column("source_provider", sa.String(length=50), nullable=True),
        sa.Column("section", sa.String(length=255), nullable=True),
        sa.Column("xpath", sa.String(length=500), nullable=True),
        sa.Column("paragraph_index", sa.Integer(), nullable=True),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("quote_checksum", sa.String(length=64), nullable=True),
        sa.Column("source_checksum", sa.String(length=64), nullable=True),
        sa.Column("span_status", sa.String(length=30), nullable=False),
        sa.Column("span_match", sa.String(length=30), nullable=True),
        sa.Column("span_similarity", sa.Float(), nullable=True),
        sa.Column("span_verification", sa.JSON(), nullable=False),
        sa.Column("claim_type", sa.String(length=100), nullable=False),
        sa.Column("substrate", sa.String(length=255), nullable=True),
        sa.Column("material_category", sa.String(length=50), nullable=True),
        sa.Column("endpoint", sa.String(length=255), nullable=True),
        sa.Column("reported_value", sa.Float(), nullable=True),
        sa.Column("reported_unit", sa.String(length=100), nullable=True),
        sa.Column("reported_text", sa.Text(), nullable=True),
        sa.Column("normalized_value", sa.Float(), nullable=True),
        sa.Column("normalized_unit", sa.String(length=100), nullable=True),
        sa.Column("unit_status", sa.String(length=50), nullable=False),
        sa.Column("unit_reason", sa.Text(), nullable=True),
        sa.Column("mapped_target", sa.String(length=100), nullable=True),
        sa.Column("conditions", sa.JSON(), nullable=False),
        sa.Column("assay_method", sa.String(length=255), nullable=True),
        sa.Column("degradation_products", sa.JSON(), nullable=False),
        sa.Column("protein_accession", sa.String(length=50), nullable=True),
        sa.Column("protein_mapping_status", sa.String(length=50), nullable=False),
        sa.Column("extraction_method", sa.String(length=50), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=True),
        sa.Column("prompt_version", sa.String(length=100), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("confidence_components", sa.JSON(), nullable=False),
        sa.Column("flags", sa.JSON(), nullable=False),
        sa.Column("verification", sa.JSON(), nullable=False),
        sa.Column("reviewer_status", sa.String(length=50), nullable=False),
        sa.ForeignKeyConstraint(
            ["candidate_claim_id"], ["candidate_claims.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["publication_id"], ["publications.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_lit_span_claim", "literature_evidence_spans", ["candidate_claim_id"], unique=False
    )
    op.create_index("ix_lit_span_work", "literature_evidence_spans", ["work_id"], unique=False)
    op.create_index(
        "ix_lit_span_status", "literature_evidence_spans", ["span_status"], unique=False
    )
    op.create_index(
        "ix_literature_evidence_spans_publication_id",
        "literature_evidence_spans",
        ["publication_id"],
        unique=False,
    )
    op.create_index(
        "ix_literature_evidence_spans_reviewer_status",
        "literature_evidence_spans",
        ["reviewer_status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_literature_evidence_spans_reviewer_status", table_name="literature_evidence_spans"
    )
    op.drop_index(
        "ix_literature_evidence_spans_publication_id", table_name="literature_evidence_spans"
    )
    op.drop_index("ix_lit_span_status", table_name="literature_evidence_spans")
    op.drop_index("ix_lit_span_work", table_name="literature_evidence_spans")
    op.drop_index("ix_lit_span_claim", table_name="literature_evidence_spans")
    op.drop_table("literature_evidence_spans")
