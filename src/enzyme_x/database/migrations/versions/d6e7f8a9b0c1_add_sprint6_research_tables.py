"""add Sprint 6 research tables (additive)

Revision ID: d6e7f8a9b0c1
Revises: c41a9e02d7b4
Create Date: 2026-12-27

New tables only: acquisition_evaluations (retrospective simulation
results), research_budgets (explicit resource budgets), and
research_comparisons (iteration comparisons with confound flags).
Existing tables, iterations, predictions and review records are
untouched; historical data is preserved by construction.
"""

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op

revision: str = "d6e7f8a9b0c1"
down_revision: str | None = "c41a9e02d7b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "acquisition_evaluations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("benchmark_id", sa.String(length=64), nullable=False),
        sa.Column("target_key", sa.String(length=100), nullable=False),
        sa.Column("strategy", sa.String(length=50), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("curve", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("evidence_class", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_acq_eval_target_strategy", "acquisition_evaluations", ["target_key", "strategy"]
    )
    op.create_index(
        "ix_acquisition_evaluations_benchmark_id", "acquisition_evaluations", ["benchmark_id"]
    )

    op.create_table(
        "research_budgets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=True),
        sa.Column("label", sa.String(length=255), nullable=False),
        sa.Column("cpu_budget", sa.Float(), nullable=True),
        sa.Column("gpu_budget", sa.Float(), nullable=True),
        sa.Column("max_wall_time_seconds", sa.Float(), nullable=True),
        sa.Column("storage_budget_mb", sa.Float(), nullable=True),
        sa.Column("max_tasks", sa.Integer(), nullable=True),
        sa.Column("max_llm_calls", sa.Integer(), nullable=True),
        sa.Column("max_literature_requests", sa.Integer(), nullable=True),
        sa.Column("max_retries", sa.Integer(), nullable=True),
        sa.Column("consumed", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["research_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_research_budget_session", "research_budgets", ["session_id"])
    op.create_index("ix_research_budgets_session_id", "research_budgets", ["session_id"])

    op.create_table(
        "research_comparisons",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=True),
        sa.Column("iteration_a_id", sa.String(length=36), nullable=False),
        sa.Column("iteration_b_id", sa.String(length=36), nullable=False),
        sa.Column("comparison", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["research_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["iteration_a_id"], ["research_iterations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["iteration_b_id"], ["research_iterations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_research_comparison_session", "research_comparisons", ["session_id"])
    op.create_index("ix_research_comparisons_session_id", "research_comparisons", ["session_id"])


def downgrade() -> None:
    op.drop_table("research_comparisons")
    op.drop_table("research_budgets")
    op.drop_table("acquisition_evaluations")
