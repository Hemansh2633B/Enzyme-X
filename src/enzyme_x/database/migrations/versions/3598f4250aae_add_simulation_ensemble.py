"""add optional schema-v2 ensemble dispersion to simulation runs

Revision ID: 3598f4250aae
Revises: c4a7e9f12b63
Create Date: 2027-01-01

The JSON column is additive. Existing runs receive an empty object and remain
explicitly missing; no ensemble values are inferred or backfilled.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "3598f4250aae"
down_revision: str | None = "c4a7e9f12b63"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("simulation_runs", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "ensemble",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'{}'"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("simulation_runs", schema=None) as batch_op:
        batch_op.drop_column("ensemble")
