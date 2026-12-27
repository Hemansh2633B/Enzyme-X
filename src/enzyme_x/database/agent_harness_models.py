"""Agent-harness runtime tables (Milestone 1).

Execution metadata for the optional agent runtime: which task ran on which
thread, which model aliases were routed with what rationale, how much of each
budget was consumed, and which checkpoint ids exist.

These tables deliberately contain **no scientific state** — no claims,
measurements, papers, experiments or model-registry entries. An agent only ever
returns a proposal; EGIR services remain the sole writers of scientific records.
Rows are FK-bound to ``research_sessions`` / ``research_iterations`` /
``research_tasks`` so a runtime task can never exist without EGIR context.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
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

from enzyme_x.database.models import Base, _new_id, _utcnow


class AgentHarnessTask(Base):
    __tablename__ = "agent_harness_tasks"
    __table_args__ = (
        UniqueConstraint("thread_id", name="uq_agent_harness_thread"),
        Index("ix_agent_harness_session_status", "session_id", "status"),
        Index("ix_agent_harness_parent", "parent_thread_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    thread_id: Mapped[str] = mapped_column(String(200), nullable=False)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_iterations.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    research_task_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_tasks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    parent_thread_id: Mapped[str | None] = mapped_column(String(200), nullable=True)

    role: Mapped[str] = mapped_column(String(30), nullable=False)
    task_type: Mapped[str] = mapped_column(String(100), nullable=False, default="research")
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    engine: Mapped[str] = mapped_column(String(40), nullable=False, default="fake")
    objective: Mapped[str] = mapped_column(Text, nullable=False, default="")
    payload_keys: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    route: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    usage: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    checkpoints: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    adapter_state: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    events: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_class: Mapped[str | None] = mapped_column(String(100), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    delegation_depth: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    actor: Mapped[str] = mapped_column(String(100), nullable=False, default="harness")
    correlation_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    wall_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


__all__ = ["AgentHarnessTask"]
