"""add canonical simulation features and coverage to prediction datasets

Revision ID: c4a7e9f12b63
Revises: f2a7c91e4d06
Create Date: 2027-01-01

The JSON block is additive.  Existing rows receive an empty object and therefore
remain all-missing; the builder never backfills them from simulation_feature_sets.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4a7e9f12b63"
down_revision: str | None = "f2a7c91e4d06"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("dataset_observations", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "simulation_features",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'{}'"),
            )
        )
    with op.batch_alter_table("prediction_datasets", schema=None) as batch_op:
        batch_op.add_column(sa.Column("simulation_coverage", sa.Float(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("prediction_datasets", schema=None) as batch_op:
        batch_op.drop_column("simulation_coverage")
    with op.batch_alter_table("dataset_observations", schema=None) as batch_op:
        batch_op.drop_column("simulation_features")
