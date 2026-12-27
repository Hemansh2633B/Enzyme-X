"""add agent harness runtime schema (Milestone 1)

Execution metadata only: ``agent_harness_tasks`` records thread identity, routing
decisions, usage meters and checkpoint pointers for the optional agent runtime.
Rows are FK-bound to research_sessions / research_iterations / research_tasks.
No scientific tables are created or altered here.

Revision ID: 3f9c1d7a52be
Revises: 96ecf336d02e
Create Date: 2026-12-27 23:55:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "3f9c1d7a52be"
down_revision: str | None = "96ecf336d02e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "agent_harness_tasks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("thread_id", sa.String(length=200), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("iteration_id", sa.String(length=36), nullable=True),
        sa.Column("research_task_id", sa.String(length=36), nullable=True),
        sa.Column("parent_thread_id", sa.String(length=200), nullable=True),
        sa.Column("role", sa.String(length=30), nullable=False),
        sa.Column("task_type", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("engine", sa.String(length=40), nullable=False),
        sa.Column("objective", sa.Text(), nullable=False),
        sa.Column("payload_keys", sa.JSON(), nullable=False),
        sa.Column("route", sa.JSON(), nullable=False),
        sa.Column("usage", sa.JSON(), nullable=False),
        sa.Column("checkpoints", sa.JSON(), nullable=False),
        sa.Column("adapter_state", sa.JSON(), nullable=False),
        sa.Column("events", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("error_class", sa.String(length=100), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("delegation_depth", sa.Integer(), nullable=False),
        sa.Column("actor", sa.String(length=100), nullable=False),
        sa.Column("correlation_id", sa.String(length=100), nullable=True),
        sa.Column("wall_seconds", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["research_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["iteration_id"], ["research_iterations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["research_task_id"], ["research_tasks.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("thread_id", name="uq_agent_harness_thread"),
    )
    with op.batch_alter_table("agent_harness_tasks", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_agent_harness_tasks_session_id"), ["session_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_agent_harness_tasks_iteration_id"), ["iteration_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_agent_harness_tasks_research_task_id"),
            ["research_task_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_agent_harness_session_status", ["session_id", "status"], unique=False
        )
        batch_op.create_index("ix_agent_harness_parent", ["parent_thread_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("agent_harness_tasks", schema=None) as batch_op:
        batch_op.drop_index("ix_agent_harness_parent")
        batch_op.drop_index("ix_agent_harness_session_status")
        batch_op.drop_index(batch_op.f("ix_agent_harness_tasks_research_task_id"))
        batch_op.drop_index(batch_op.f("ix_agent_harness_tasks_iteration_id"))
        batch_op.drop_index(batch_op.f("ix_agent_harness_tasks_session_id"))
    op.drop_table("agent_harness_tasks")
