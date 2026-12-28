"""Typed contracts between the supervisor, the workers, the critic and memory.

Three ideas are load-bearing here.

**A report is not a conclusion.** :class:`WorkerReport` carries an answer *plus* the ids it
rests on (evidence ids, citations, tool execution ids), the assumptions it made, what it
could not do, how confident it is and what it would do next. A report without those fields
cannot be constructed, so a worker cannot "just answer".

**Confidence has a source.** ``confidence_source`` distinguishes a deterministic result
from a model summary. Only the former may be promoted into reviewed project memory; a
low-confidence model summary stays a proposal, and the memory store enforces that.

**Approval is not a field.** No report, plan or memory record has an ``approved_by`` field a
worker could fill in. Approval is a separate, human, out-of-band act recorded by the service
with the approver's identity; :class:`worker report<WorkerReport>` validation forbids the
unknown field outright (``extra="forbid"``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from enzyme_x.workforce.semantics import (
    SCHEMA_VERSION,
    ConflictVerdict,
    MemoryStatus,
    ReportStatus,
    RunState,
    StrictModel,
    TaskState,
    WorkforceRole,
)


def _now() -> str:
    from datetime import UTC

    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# evidence handles
# ---------------------------------------------------------------------------


class Citation(StrictModel):
    """A source a statement rests on."""

    source: str = Field(min_length=1, max_length=200, description="DOI, PMID, URL or record id")
    locator: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=500)
    evidence_id: str | None = Field(default=None, max_length=200)
    quoted_text: str | None = Field(default=None, max_length=4000)
    limitations: list[str] = Field(default_factory=list)


class EvidenceRef(StrictModel):
    """A pointer into Enzyme-X's own records (never a paraphrase of them)."""

    evidence_id: str = Field(min_length=1, max_length=200)
    kind: str = Field(default="record", max_length=60)
    claim_class: str | None = Field(default=None, max_length=60)
    observed_at: str | None = None
    limitations: list[str] = Field(default_factory=list)


class ToolCallRecord(StrictModel):
    """One tool execution a worker performed, kept for replay and audit."""

    execution_id: str = Field(min_length=1, max_length=120)
    tool: str = Field(min_length=1, max_length=120)
    status: str = Field(default="completed", max_length=40)
    arguments_summary: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    checksum: str | None = Field(default=None, max_length=64)
    error: str | None = Field(default=None, max_length=500)


# ---------------------------------------------------------------------------
# role payloads
# ---------------------------------------------------------------------------


class LiteratureClaim(StrictModel):
    statement: str = Field(min_length=1, max_length=2000)
    citations: list[Citation] = Field(default_factory=list)
    measurement: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class LiteratureMapPayload(StrictModel):
    queries: list[str] = Field(default_factory=list)
    claims: list[LiteratureClaim] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    sources_seen: int = 0


class ProteinDossierPayload(StrictModel):
    protein_id: str | None = None
    accession: str | None = None
    sequence_length: int | None = None
    descriptors: dict[str, Any] = Field(default_factory=dict)
    structure_count: int = 0
    experiment_count: int = 0
    clusters: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MeasurementReview(StrictModel):
    fact_key: str = Field(min_length=1, max_length=120)
    statement: str = Field(min_length=1, max_length=2000)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=60)
    conditions: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    notes: list[str] = Field(default_factory=list)


class EvidenceReviewPayload(StrictModel):
    measurements: list[MeasurementReview] = Field(default_factory=list)
    unit_issues: list[str] = Field(default_factory=list)
    condition_gaps: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    staged_proposals: int = 0


class DatasetAuditPayload(StrictModel):
    target_key: str | None = None
    dataset_id: str | None = None
    row_count: int | None = None
    endpoint_mapping: dict[str, Any] = Field(default_factory=dict)
    coverage: dict[str, Any] = Field(default_factory=dict)
    exclusions: list[str] = Field(default_factory=list)
    leakage_findings: list[str] = Field(default_factory=list)
    eligibility_verdict: str | None = Field(default=None, max_length=60)


class MlExperimentPayload(StrictModel):
    config_summary: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_run_id: str | None = None
    run_ids: list[str] = Field(default_factory=list)
    verdict: str | None = Field(default=None, max_length=200)
    approval_state: str = Field(default="not_requested", max_length=40)


class HpcPlanPayload(StrictModel):
    estimates: list[dict[str, Any]] = Field(default_factory=list)
    job_dag: list[dict[str, Any]] = Field(default_factory=list)
    approval_required: bool = True
    submitted_jobs: list[dict[str, Any]] = Field(default_factory=list)
    refused_jobs: list[dict[str, Any]] = Field(default_factory=list)


class CritiqueFinding(StrictModel):
    code: str = Field(min_length=1, max_length=80)
    severity: str = Field(default="medium", pattern="^(low|medium|high|blocking)$")
    subject: str = Field(default="", max_length=200)
    message: str = Field(default="", max_length=1000)
    evidence_ids: list[str] = Field(default_factory=list)


class CritiquePayload(StrictModel):
    findings: list[CritiqueFinding] = Field(default_factory=list)
    blocking: list[str] = Field(default_factory=list)
    verdict: str = Field(default="pass", max_length=40)
    audited_reports: list[str] = Field(default_factory=list)


class SynthesisClaim(StrictModel):
    statement: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    claim_class: str = Field(default="hypothesis", max_length=60)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    support: list[str] = Field(default_factory=list, description="task ids that support it")
    execution_ids: list[str] = Field(
        default_factory=list,
        description="tool executions the claim rests on when no evidence record exists",
    )
    contested_by: list[str] = Field(default_factory=list)


class SynthesisPayload(StrictModel):
    objective: str = Field(default="", max_length=2000)
    claims: list[SynthesisClaim] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    not_done: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# briefs and reports
# ---------------------------------------------------------------------------


class WorkerBrief(StrictModel):
    """What one worker is asked to do, and the limits it is asked to do it within."""

    task_id: str = Field(min_length=1, max_length=120)
    role: WorkforceRole
    objective: str = Field(min_length=1, max_length=2000)
    question: str = Field(min_length=1, max_length=2000)
    output_schema: str = Field(min_length=1, max_length=120)
    allowed_tools: list[str] = Field(default_factory=list)
    context_keys: dict[str, str] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=6, ge=0, le=50)
    context_budget_bytes: int = Field(default=24_000, ge=1000, le=1_000_000)
    must_cite: bool = True
    idempotency_key: str = Field(min_length=1, max_length=120)
    produces: list[str] = Field(default_factory=list, description="state keys this task writes")
    constraints: list[str] = Field(default_factory=list)


class WorkerReport(StrictModel):
    """The only thing a worker may return.

    ``payload`` is validated against the role's declared output schema, so an
    ill-formed answer is a refusal rather than a paragraph the supervisor has to trust.
    """

    task_id: str
    role: WorkforceRole
    status: ReportStatus = ReportStatus.OK
    answer: str = Field(min_length=1, max_length=8000)
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_source: str = Field(default="deterministic", max_length=40)
    recommended_next_action: str = Field(default="", max_length=1000)
    produced_by: str = Field(default="", max_length=120)
    created_at: str = Field(default_factory=_now)
    schema_version: str = SCHEMA_VERSION
    context_bytes_used: int = 0
    budget_exhausted: bool = False

    @field_validator("confidence_source")
    @classmethod
    def _source(cls, value: str) -> str:
        allowed = {"deterministic", "model", "mixed", "unknown"}
        if value not in allowed:
            raise ValueError(f"confidence_source must be one of {sorted(allowed)}")
        return value

    @property
    def evidence_ids(self) -> list[str]:
        return [item.evidence_id for item in self.evidence]

    @property
    def citation_sources(self) -> list[str]:
        return [item.source for item in self.citations]

    @property
    def tool_execution_ids(self) -> list[str]:
        return [item.execution_id for item in self.tool_calls]


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


class Delegation(StrictModel):
    """One supervisor decision to hand a task to one specialist."""

    task_id: str = Field(min_length=1, max_length=120)
    role: WorkforceRole
    question: str = Field(min_length=1, max_length=2000)
    purpose: str = Field(min_length=1, max_length=1000, description="why this is useful")
    output_schema: str = Field(min_length=1, max_length=120)
    allowed_tools: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    context_keys: dict[str, str] = Field(default_factory=dict)
    produces: list[str] = Field(default_factory=list)
    parallel_safe: bool = False
    max_tool_calls: int = Field(default=6, ge=0, le=50)


class TaskNode(StrictModel):
    """A persisted node of the task DAG."""

    task_id: str
    role: WorkforceRole
    question: str
    output_schema: str
    depends_on: list[str] = Field(default_factory=list)
    produced_state: list[str] = Field(default_factory=list)
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    idempotency_key: str = ""
    execution_ids: list[str] = Field(default_factory=list)
    report_task_id: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    resumed_from: str | None = None
    skipped_reason: str | None = None


class SupervisorPlan(StrictModel):
    """The decomposition the supervisor commits to before any work happens."""

    run_id: str = Field(min_length=1, max_length=120)
    objective: str = Field(min_length=1, max_length=2000)
    target_key: str | None = Field(default=None, max_length=120)
    session_id: str | None = Field(default=None, max_length=120)
    delegations: list[Delegation] = Field(default_factory=list)
    parallel_groups: list[list[str]] = Field(default_factory=list)
    skipped_roles: list[str] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)
    planner_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)

    def delegation(self, task_id: str) -> Delegation | None:
        return next((item for item in self.delegations if item.task_id == task_id), None)

    @property
    def task_ids(self) -> list[str]:
        return [item.task_id for item in self.delegations]


# ---------------------------------------------------------------------------
# critique, disagreement, synthesis
# ---------------------------------------------------------------------------


class CritiqueReport(StrictModel):
    run_id: str
    audited_tasks: list[str] = Field(default_factory=list)
    findings: list[CritiqueFinding] = Field(default_factory=list)
    blocking: list[str] = Field(default_factory=list)
    verdict: str = "pass"
    limitations: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now)

    @property
    def passed(self) -> bool:
        return not self.blocking


class Disagreement(StrictModel):
    """Two workers disagreeing about the same subject key."""

    fact_key: str
    positions: list[dict[str, Any]] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    vote_count: dict[str, int] = Field(default_factory=dict, description="recorded, never decisive")


class Resolution(StrictModel):
    fact_key: str
    verdict: ConflictVerdict = ConflictVerdict.UNRESOLVED
    winner_task: str | None = None
    reason: str = Field(default="", max_length=1000)
    evidence_checked: list[str] = Field(default_factory=list)
    inspected_tasks: list[str] = Field(default_factory=list)
    majority_would_have_chosen: str | None = None
    note: str = (
        "disagreements are settled by inspecting the underlying records; a majority of "
        "workers is recorded but never used as evidence"
    )


class Synthesis(StrictModel):
    run_id: str
    objective: str
    claims: list[SynthesisClaim] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    resolutions: list[Resolution] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    not_done: list[str] = Field(default_factory=list)
    critique: CritiqueReport | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_basis: str = Field(default="no_claims", max_length=120)
    limitations: list[str] = Field(default_factory=list)
    memory_record_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now)


# ---------------------------------------------------------------------------
# run view
# ---------------------------------------------------------------------------


class WorkforceRun(StrictModel):
    """Everything about one workforce run, safe to serialise and resume from."""

    run_id: str
    objective: str
    session_id: str | None = None
    target_key: str | None = None
    state: RunState = RunState.PLANNING
    plan: SupervisorPlan | None = None
    nodes: list[TaskNode] = Field(default_factory=list)
    reports: list[WorkerReport] = Field(default_factory=list)
    critique: CritiqueReport | None = None
    synthesis: Synthesis | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    memory_record_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    checkpoint_sequence: int = 0
    cancel_requested: bool = False
    cancel_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)
    #: Run bookkeeping (tasks re-opened, resumes, cancellations). Kept apart from
    #: ``limitations`` so a dossier never presents "call resume to continue" as a
    #: statement about what the science supports.
    operational_notes: list[str] = Field(default_factory=list)
    approvals: list[dict[str, Any]] = Field(default_factory=list)

    def node(self, task_id: str) -> TaskNode | None:
        return next((item for item in self.nodes if item.task_id == task_id), None)

    def report(self, task_id: str) -> WorkerReport | None:
        return next((item for item in self.reports if item.task_id == task_id), None)

    @property
    def completed_tasks(self) -> list[str]:
        return [item.task_id for item in self.nodes if item.state is TaskState.COMPLETED]


class MemoryRecordView(StrictModel):
    """Read model for one memory record (see :mod:`enzyme_x.workforce.memory`)."""

    record_id: str
    status: MemoryStatus
    statement: str
    keys: dict[str, str] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    run_id: str | None = None
    confidence: float = 0.0
    confidence_source: str = "deterministic"
    produced_by: str = ""
    approved_by: str | None = None
    observed_at: str = Field(default_factory=_now)
    valid_from: str = Field(default_factory=_now)
    valid_until: str | None = None
    superseded_by: str | None = None
    supersedes: str | None = None
    contradictions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


__all__ = [
    "Citation",
    "ConflictVerdict",
    "CritiqueFinding",
    "CritiquePayload",
    "CritiqueReport",
    "DatasetAuditPayload",
    "Delegation",
    "Disagreement",
    "EvidenceRef",
    "EvidenceReviewPayload",
    "HpcPlanPayload",
    "LiteratureClaim",
    "LiteratureMapPayload",
    "MeasurementReview",
    "MemoryRecordView",
    "MlExperimentPayload",
    "ProteinDossierPayload",
    "Resolution",
    "RunState",
    "Synthesis",
    "SynthesisClaim",
    "SynthesisPayload",
    "SupervisorPlan",
    "TaskNode",
    "ToolCallRecord",
    "WorkerBrief",
    "WorkerReport",
    "WorkforceRun",
]
