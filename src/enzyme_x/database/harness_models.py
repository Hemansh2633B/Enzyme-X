"""Execution-harness tables (Milestone H1).

These tables record *how* an agent run executed — planning, step status,
budgets, tool invocations and provenance. They intentionally do **not** hold
scientific state: no proteins, publications, experiments, evidence claims or
model artefacts. Anything an agent learns from a tool is written by the
canonical service into the Phase 1–4 tables; the harness only references it.

Every run is bound to an EGIR ``research_sessions`` row by a non-null foreign
key, and approval decisions live in EGIR ``research_decisions`` (referenced by
id), so EGIR remains the single control plane.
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
from sqlalchemy.orm import Mapped, mapped_column, relationship

from enzyme_x.database.models import Base, _new_id, _utcnow


class HarnessRun(Base):
    __tablename__ = "harness_runs"
    __table_args__ = (
        UniqueConstraint("thread_id", name="uq_harness_run_thread"),
        Index("ix_harness_run_session_state", "session_id", "state"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_iterations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    engine: Mapped[str] = mapped_column(String(30), nullable=False, default="deterministic")
    state: Mapped[str] = mapped_column(String(40), nullable=False, default="created", index=True)
    thread_id: Mapped[str] = mapped_column(String(100), nullable=False)
    actor: Mapped[str] = mapped_column(String(100), nullable=False, default="harness")
    policy: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    budgets: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    budget_usage: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    options: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    plan: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    pending_step: Mapped[str | None] = mapped_column(String(120), nullable=True)
    pending_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    limitations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    checkpoint_sequence: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    checkpoint_store: Mapped[str] = mapped_column(String(30), default="filesystem", nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    steps: Mapped[list[HarnessStep]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    invocations: Mapped[list[HarnessToolInvocation]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class HarnessStep(Base):
    __tablename__ = "harness_steps"
    __table_args__ = (
        UniqueConstraint("run_id", "step_key", name="uq_harness_step_key"),
        Index("ix_harness_step_run_status", "run_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("harness_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_key: Mapped[str] = mapped_column(String(120), nullable=False)
    step_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tool_name: Mapped[str] = mapped_column(String(120), nullable=False)
    risk: Mapped[str | None] = mapped_column(String(30), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    arguments: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    output_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_class: Mapped[str | None] = mapped_column(String(100), nullable=True)
    requirements: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    gate: Mapped[str | None] = mapped_column(String(30), nullable=True)
    approval_decision_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    provenance: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    run: Mapped[HarnessRun] = relationship(back_populates="steps")


class HarnessToolInvocation(Base):
    __tablename__ = "harness_tool_invocations"
    __table_args__ = (
        UniqueConstraint("execution_id", name="uq_harness_invocation_execution"),
        Index("ix_harness_invocation_run_tool", "run_id", "tool_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("harness_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("harness_steps.id", ondelete="SET NULL"), nullable=True
    )
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    step_key: Mapped[str | None] = mapped_column(String(120), nullable=True)
    tool_name: Mapped[str] = mapped_column(String(120), nullable=False)
    service: Mapped[str] = mapped_column(String(200), nullable=False)
    service_version: Mapped[str] = mapped_column(String(50), nullable=False, default="1.0.0")
    tool_version: Mapped[str] = mapped_column(String(50), nullable=False, default="1.0.0")
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    gate: Mapped[str | None] = mapped_column(String(30), nullable=True)
    evidence_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    input_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    output_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    artifacts: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    limitations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_class: Mapped[str | None] = mapped_column(String(100), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    run: Mapped[HarnessRun] = relationship(back_populates="invocations")
