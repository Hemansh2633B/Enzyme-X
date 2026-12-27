"""Phase 4 autonomous-research tables.

Append-oriented history: sessions, iterations, tasks, agent executions,
gaps, questions, hypotheses, searches, candidate claims, reviews,
decisions, dataset-change proposals and events. Nothing here duplicates
Phase 1 proteins/publications/experiments/evidence_claims — candidate
claims are *staged* records that only become experiments/claims after
verification + human (or configured policy) approval via the Phase 1
ingestion service. Rejected/contradictory claims are retained forever.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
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


class ResearchSession(Base):
    __tablename__ = "research_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="created", nullable=False, index=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    budgets: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    baseline: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    llm_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    current_iteration: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    termination_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    correlation_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    iterations: Mapped[list[ResearchIteration]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class ResearchIteration(Base):
    __tablename__ = "research_iterations"
    __table_args__ = (
        UniqueConstraint("session_id", "number", name="uq_research_iteration_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String(50), default="created", nullable=False)
    result: Mapped[str | None] = mapped_column(String(100), nullable=True)
    objective: Mapped[str] = mapped_column(Text, nullable=False, default="")
    step_status: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    indicators_before: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    indicators_after: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    scorecard: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    synthesis: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="iterations")


class ResearchTask(Base):
    __tablename__ = "research_tasks"
    __table_args__ = (Index("ix_task_session_status", "session_id", "status"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    agent_role: Mapped[str] = mapped_column(String(50), nullable=False)
    task_type: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False, index=True)
    dependencies: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    result: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class AgentExecution(Base):
    __tablename__ = "agent_executions"
    __table_args__ = (Index("ix_agent_exec_session", "session_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    task_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_tasks.id", ondelete="SET NULL"),
        nullable=True,
    )
    agent_role: Mapped[str] = mapped_column(String(50), nullable=False)
    provider_name: Mapped[str] = mapped_column(String(100), nullable=False, default="deterministic")
    model_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    model_revision: Mapped[str | None] = mapped_column(String(255), nullable=True)
    endpoint_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    prompt_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_schema_version: Mapped[str] = mapped_column(String(50), default="1.0.0", nullable=False)
    output_schema_version: Mapped[str] = mapped_column(String(50), default="1.0.0", nullable=False)
    generation_config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    input_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    output_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    token_usage: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    runtime_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(50), default="skipped", nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="completed", nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    correlation_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class KnowledgeGap(Base):
    __tablename__ = "knowledge_gaps"
    __table_args__ = (
        UniqueConstraint("session_id", "gap_key", name="uq_gap_session_key"),
        Index("ix_gap_status_priority", "status", "priority"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    gap_key: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    priority: Mapped[str] = mapped_column(String(20), default="medium", nullable=False)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    related_protein_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    related_target: Mapped[str | None] = mapped_column(String(100), nullable=True)
    supporting_records: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(
        String(50), default="identified", nullable=False, index=True
    )
    resolution_evidence: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    first_seen_iteration: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_seen_iteration: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ResearchQuestion(Base):
    __tablename__ = "research_questions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    gap_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("knowledge_gaps.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    objective: Mapped[str] = mapped_column(Text, nullable=False, default="")
    protein_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    target_endpoint: Mapped[str | None] = mapped_column(String(255), nullable=True)
    evidence_types: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    sources: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    expected_output: Mapped[str] = mapped_column(Text, nullable=False, default="")
    success_criteria: Mapped[str] = mapped_column(Text, nullable=False, default="")
    retrieval_budget: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    search_queries: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    priority: Mapped[str] = mapped_column(String(20), default="medium", nullable=False)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(50), default="proposed", nullable=False, index=True)
    result: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ResearchHypothesis(Base):
    __tablename__ = "research_hypotheses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    supporting_evidence: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    contradictory_evidence: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    assumptions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    protein_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    substrates: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    measurable_outcome: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[str] = mapped_column(String(50), default="low", nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="proposed", nullable=False, index=True)
    source_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ResearchSearch(Base):
    __tablename__ = "research_searches"
    __table_args__ = (Index("ix_search_session_query", "session_id", "query_hash"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    question_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_questions.id", ondelete="SET NULL"),
        nullable=True,
    )
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    returned_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    result_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    new_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duplicate_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class CandidateClaim(Base):
    """Staged extracted claim. Becomes Experiment/EvidenceClaim only after
    verification + approval (governance), never before."""

    __tablename__ = "candidate_claims"
    __table_args__ = (
        UniqueConstraint("dedup_key", name="uq_candidate_claim_dedup"),
        Index("ix_candidate_session_status", "session_id", "status"),
        Index("ix_candidate_review", "review_status"),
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
        ForeignKey("research_iterations.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    search_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_searches.id", ondelete="SET NULL"),
        nullable=True,
    )
    publication_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("publications.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    protein_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("proteins.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    substrate_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("substrates.id", ondelete="SET NULL"),
        nullable=True,
    )
    claim_type: Mapped[str] = mapped_column(
        String(100), default="substrate_activity", nullable=False
    )
    endpoint: Mapped[str | None] = mapped_column(String(255), nullable=True)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    value_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(100), nullable=True)
    conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    assay_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    degradation_products: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    substrate_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    material_category: Mapped[str | None] = mapped_column(String(50), nullable=True)
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_location: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    evidence_category: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    evidence_type: Mapped[str] = mapped_column(String(50), default="unknown", nullable=False)
    extraction_method: Mapped[str] = mapped_column(
        String(50), default="deterministic", nullable=False
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(
        String(50), default="discovered", nullable=False, index=True
    )
    verification: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    eligibility: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(50), default="pending", nullable=False, index=True
    )
    applied_experiment_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="SET NULL"),
        nullable=True,
    )
    applied_evidence_claim_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    dedup_key: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ClaimReview(Base):
    __tablename__ = "claim_reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("candidate_claims.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reviewer: Mapped[str] = mapped_column(String(100), nullable=False, default="local-reviewer")
    action: Mapped[str] = mapped_column(String(50), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    previous_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    new_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    previous_review_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    new_review_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class ResearchDecision(Base):
    __tablename__ = "research_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    decision_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="recorded", nullable=False)
    decided_by: Mapped[str] = mapped_column(String(100), nullable=False, default="system")
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class DatasetChangeProposal(Base):
    __tablename__ = "dataset_change_proposals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    target_key: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    previous_dataset_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    candidate_dataset_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    added_experiment_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    added_claim_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    removed_experiment_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    modified_records: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    validation_report: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    approval_status: Mapped[str] = mapped_column(
        String(50), default="proposed", nullable=False, index=True
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ResearchEvent(Base):
    __tablename__ = "research_events"
    __table_args__ = (Index("ix_event_session_created", "session_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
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
    task_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_tasks.id", ondelete="SET NULL"),
        nullable=True,
    )
    event_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    state_from: Mapped[str | None] = mapped_column(String(50), nullable=True)
    state_to: Mapped[str | None] = mapped_column(String(50), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class ResearchBudget(Base):
    """Explicit resource budget for a research session/iteration (§23).

    Enforcement is by IterationManager.check_budget before execution:
    exceeding any bound refuses the run with a recorded reason. Actual
    consumption is tracked in ``consumed`` (tasks, LLM calls, literature
    requests, wall time) alongside the operator-set limits.
    """

    __tablename__ = "research_budgets"
    __table_args__ = (Index("ix_research_budget_session", "session_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    label: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    cpu_budget: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_budget: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_wall_time_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    storage_budget_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tasks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_llm_calls: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_literature_requests: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_retries: Mapped[int | None] = mapped_column(Integer, nullable=True)
    consumed: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class ResearchComparison(Base):
    """Persisted comparison between research iterations (§26).

    Stores both the headline deltas and the protocol-confound flags
    (dataset version / evaluation-condition differences) so genuine
    improvement is never confused with changed measurement conditions.
    """

    __tablename__ = "research_comparisons"
    __table_args__ = (Index("ix_research_comparison_session", "session_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    iteration_a_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_iterations.id", ondelete="CASCADE"), nullable=False
    )
    iteration_b_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_iterations.id", ondelete="CASCADE"), nullable=False
    )
    comparison: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
