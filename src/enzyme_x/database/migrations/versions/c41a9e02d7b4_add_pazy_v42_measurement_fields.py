"""add PAZy v4.2 measurement fields to experiments (additive)

Revision ID: c41a9e02d7b4
Revises: 301028cf559a
Create Date: 2026-12-27

Additive only: new nullable columns preserve PAZy v4.2 metric/analyte,
qualifier, categorical result, reported result, uncertainty, replicate
counts, digitisation status and protein/assay provenance. Existing rows
keep NULLs — missing PAZy fields are never back-filled with guesses.
"""

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op

revision: str = "c41a9e02d7b4"
down_revision: str | None = "301028cf559a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | None = None

_COLUMNS = [
    ("metric_type", sa.String(length=100)),
    ("analyte", sa.String(length=255)),
    ("qualifier", sa.String(length=50)),
    ("categorical_result", sa.String(length=100)),
    ("reported_result", sa.Text()),
    ("uncertainty_value", sa.Float()),
    ("uncertainty_type", sa.String(length=50)),
    ("replicate_n", sa.Integer()),
    ("replicate_n_reported", sa.String(length=100)),
    ("value_is_digitized", sa.Boolean()),
    ("reference_role", sa.String(length=100)),
    ("is_representative", sa.Boolean()),
    ("representative_group", sa.String(length=100)),
]


def upgrade() -> None:
    for name, type_ in _COLUMNS:
        op.add_column("experiments", sa.Column(name, type_, nullable=True))
    op.add_column(
        "experiments",
        sa.Column("supporting_types", sa.JSON(), nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("experiments", "supporting_types")
    for name, _ in reversed(_COLUMNS):
        op.drop_column("experiments", name)
