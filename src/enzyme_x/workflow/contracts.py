"""Typed records the workflow hands back to EGIR, and the dossier contract.

Everything here is a *result*, not a state owner. EGIR persists the values on its own rows;
this module only decides what a well-formed result is. The important rules:

* a quantitative result must name its **denominator** (how many things the number is over)
  and either an uncertainty or a written reason there is none, so a number cannot arrive
  without the information needed to read it;
* a finding that rests on literature or experiment must carry evidence ids or citations;
* experimental observations and computational predictions are different types, in different
  lists — nothing can drift from one to the other;
* an artifact reference carries a checksum or explicitly says the checksum is missing.

Those rules are enforced by validators, so a dossier that would overstate its support is
refused at construction time rather than published and caught later.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from pydantic import Field, field_validator, model_validator

from enzyme_x.workflow.semantics import (
    SCHEMA_VERSION,
    ApprovalKind,
    ClaimClass,
    DossierIntegrityError,
    IterationVerdict,
    OperationState,
    ProgressKind,
    StageStatus,
    StopReason,
    WorkflowStage,
    WorkflowType,
)
from enzyme_x.workforce.contracts import Citation
from enzyme_x.workforce.semantics import StrictModel


def _now() -> str:
    return datetime.now(UTC).isoformat()


def now_iso() -> str:
    """Current UTC timestamp (public so the dossier builder can pin one per artifact)."""

    return _now()


def digest(payload: Any) -> str:
    """Stable SHA-256 over a JSON-safe payload."""

    body = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# scope
# ---------------------------------------------------------------------------


class StopCriteria(StrictModel):
    """When this session must stop. Declared before any work starts."""

    max_iterations: int = Field(default=3, ge=1, le=50)
    max_consecutive_plateau: int = Field(default=2, ge=1, le=10)
    require_approval: bool = True
    min_verified_evidence: int = Field(default=1, ge=1)
    stop_without_new_evidence_rounds: int = Field(default=2, ge=1, le=10)
    stop_on_repeated_failures: int = Field(default=2, ge=1, le=10)
    note: str = ""


class SuccessCriterion(StrictModel):
    """A criterion that says, in advance, what would count as success."""

    key: str = Field(min_length=1, max_length=80)
    statement: str = Field(min_length=1, max_length=500)
    measurable_by: str = Field(
        min_length=1, max_length=200, description="Which record or measure makes this checkable"
    )
    satisfied: bool | None = None
    note: str = ""


class FalsifiableQuestion(StrictModel):
    """A question this iteration is trying to answer, and what would falsify it."""

    question: str = Field(min_length=1, max_length=500)
    falsified_if: str = Field(min_length=1, max_length=500)
    addressed_by: WorkflowStage | None = None
    status: str = Field(default="open", pattern="^(open|answered|unresolved|unanswerable)$")
    answer: str | None = Field(default=None, max_length=1000)
    evidence_ids: list[str] = Field(default_factory=list)


class Scope(StrictModel):
    """Objective, boundaries, success criteria and falsifiable questions."""

    objective: str = Field(min_length=1, max_length=2000)
    workflow: WorkflowType
    iteration: int = Field(default=1, ge=1)
    in_scope: list[str] = Field(default_factory=list)
    out_of_scope: list[str] = Field(default_factory=list)
    success_criteria: list[SuccessCriterion] = Field(default_factory=list)
    falsifiable_questions: list[FalsifiableQuestion] = Field(default_factory=list)
    stop_criteria: StopCriteria = Field(default_factory=StopCriteria)
    required_inputs: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now)

    @model_validator(mode="after")
    def _falsifiable(self) -> Scope:
        if not self.falsifiable_questions:
            raise ValueError("a scope needs at least one falsifiable question")
        for question in self.falsifiable_questions:
            if not question.falsified_if.strip():
                raise ValueError("every question needs an explicit falsification condition")
        if not self.success_criteria:
            raise ValueError("a scope needs at least one success criterion")
        return self


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------


class IterationBudget(StrictModel):
    """Per-iteration limits. Every one of them is charged, not merely documented."""

    searches: int = Field(default=4, ge=0, le=200)
    tool_calls: int = Field(default=24, ge=0, le=2000)
    tokens: int = Field(default=0, ge=0, description="0 = no model tokens are spent")
    cost_usd: float = Field(default=0.0, ge=0.0)
    wall_time_seconds: int = Field(default=900, ge=1)
    hpc_jobs: int = Field(default=0, ge=0, le=100)

    def as_dict(self) -> dict[str, float]:
        return {
            "searches": float(self.searches),
            "tool_calls": float(self.tool_calls),
            "tokens": float(self.tokens),
            "cost_usd": float(self.cost_usd),
            "wall_time_seconds": float(self.wall_time_seconds),
            "hpc_jobs": float(self.hpc_jobs),
        }


class BudgetUsage(StrictModel):
    """What an iteration has spent so far."""

    searches: float = 0.0
    tool_calls: float = 0.0
    tokens: float = 0.0
    cost_usd: float = 0.0
    wall_time_seconds: float = 0.0
    hpc_jobs: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "searches": self.searches,
            "tool_calls": self.tool_calls,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "wall_time_seconds": self.wall_time_seconds,
            "hpc_jobs": self.hpc_jobs,
        }

    def charge(self, budget: IterationBudget, **delta: float) -> BudgetUsage:
        """Return a new usage with ``delta`` applied, or refuse if it would exceed a limit."""

        limits = budget.as_dict()
        current = self.as_dict()
        violations: list[str] = []
        merged: dict[str, float] = {}
        for key, amount in delta.items():
            if key not in limits:
                raise ValueError(f"unknown budget dimension {key!r}")
            merged[key] = current.get(key, 0.0) + float(amount)
            if merged[key] > limits[key]:
                violations.append(
                    f"{key}: {current.get(key, 0.0):g} + {float(amount):g} > {limits[key]:g}"
                )
        if violations:
            from enzyme_x.workflow.semantics import BudgetRefusedError

            raise BudgetRefusedError(
                "per-iteration budget would be exceeded: " + "; ".join(violations)
            )
        updated = current | merged
        return BudgetUsage(**updated)

    def exhausted(self, budget: IterationBudget) -> list[str]:
        limits = budget.as_dict()
        current = self.as_dict()
        return [key for key, limit in limits.items() if current.get(key, 0.0) >= limit]


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------


class StageReport(StrictModel):
    """What one stage did. Persisted in EGIR ``step_status`` alongside the result."""

    stage: WorkflowStage
    status: StageStatus = StageStatus.PENDING
    summary: str = ""
    blocked_reason: str | None = None
    error: str | None = None
    usage: dict[str, float] = Field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None


class EvidenceAudit(StrictModel):
    """The baseline audit: what the project already knows before this iteration."""

    publications: int = Field(default=0, ge=0)
    verified_claims: int = Field(default=0, ge=0)
    candidate_claims: int = Field(default=0, ge=0)
    contradictory_claims: int = Field(default=0, ge=0)
    pending_review: int = Field(default=0, ge=0)
    applied_experiments: int = Field(default=0, ge=0)
    open_gaps: int = Field(default=0, ge=0)
    datasets: dict[str, dict[str, Any]] = Field(default_factory=dict)
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    evidence_classes: dict[str, int] = Field(default_factory=dict)
    unavailable: list[str] = Field(default_factory=list)
    note: str = ""


class DiscoveryReport(StrictModel):
    """What the literature/database discovery stage actually retrieved."""

    queries: list[str] = Field(default_factory=list)
    searches_run: int = Field(default=0, ge=0)
    new_publications: int = Field(default=0, ge=0)
    duplicate_publications: int = Field(default=0, ge=0)
    skipped_queries: list[str] = Field(default_factory=list)
    search_ids: list[str] = Field(default_factory=list)
    publication_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class VerificationReport(StrictModel):
    """Source verification and candidate-claim staging for this iteration."""

    candidates_created: int = Field(default=0, ge=0)
    candidates_duplicate: int = Field(default=0, ge=0)
    verified: int = Field(default=0, ge=0)
    contradictory: int = Field(default=0, ge=0)
    insufficient: int = Field(default=0, ge=0)
    claim_ids: list[str] = Field(default_factory=list)
    verified_claim_ids: list[str] = Field(default_factory=list)
    contradictory_claim_ids: list[str] = Field(default_factory=list)
    note: str = ""


class ExperimentDesign(StrictModel):
    """A proposed experiment, its seeds, its cost estimate and what it needs approved."""

    kind: str = Field(default="analysis", pattern="^(analysis|training|hpc|replication)$")
    question: str = Field(min_length=1, max_length=500)
    config: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=list)
    baseline: str | None = None
    resource_estimates: list[dict[str, Any]] = Field(default_factory=list)
    job_dag: list[dict[str, Any]] = Field(default_factory=list)
    approvals_required: list[ApprovalKind] = Field(default_factory=list)
    workforce_run_id: str | None = None
    source_task: str | None = None
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _estimates_are_labelled(self) -> ExperimentDesign:
        for estimate in self.resource_estimates:
            basis = str(estimate.get("basis") or "")
            if not basis:
                raise ValueError("every resource estimate must carry its basis")
            if "estimat" not in basis and "measure" not in basis:
                raise ValueError(f"estimate basis {basis!r} does not say whether it was measured")
        return self


class ApprovalRequest(StrictModel):
    """An approval the workflow needed, whether it was granted, and by whom."""

    kind: ApprovalKind
    target: str = Field(min_length=1, max_length=200)
    required_for: str = Field(min_length=1, max_length=300)
    granted: bool = False
    approved_by: str | None = None
    note: str = ""
    recorded_at: str | None = None


# ---------------------------------------------------------------------------
# dossier pieces
# ---------------------------------------------------------------------------


class Finding(StrictModel):
    """An evidence-backed statement."""

    statement: str = Field(min_length=1, max_length=1500)
    claim_class: ClaimClass
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_basis: str = Field(default="unspecified", max_length=120)
    source_task: str | None = Field(default=None, max_length=120)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _supported(self) -> Finding:
        sourced = self.claim_class in {
            ClaimClass.LITERATURE,
            ClaimClass.DATABASE,
            ClaimClass.EXPERIMENTAL,
        }
        if sourced and not self.evidence_ids and not self.citations:
            raise ValueError(
                "a literature/database/experimental finding needs an evidence id or a citation"
            )
        return self


class Observation(StrictModel):
    """A measurement that exists in the project's records — not a prediction."""

    statement: str = Field(min_length=1, max_length=1000)
    endpoint: str | None = Field(default=None, max_length=120)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=40)
    conditions: dict[str, Any] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    reviewed_by: str | None = None
    claim_class: ClaimClass = ClaimClass.EXPERIMENTAL

    @field_validator("claim_class")
    @classmethod
    def _experimental(cls, value: ClaimClass) -> ClaimClass:
        if value is not ClaimClass.EXPERIMENTAL:
            raise ValueError("an observation is an experimental record; predictions are separate")
        return value


class Prediction(StrictModel):
    """A computational result. Always names the model or run that produced it."""

    statement: str = Field(min_length=1, max_length=1000)
    model_id: str = Field(min_length=1, max_length=200)
    run_id: str | None = Field(default=None, max_length=120)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=40)
    uncertainty: float | None = None
    domain_note: str = Field(
        default="", max_length=500, description="Where the model was and was not validated"
    )
    claim_class: ClaimClass = ClaimClass.COMPUTATIONAL

    @field_validator("claim_class")
    @classmethod
    def _computational(cls, value: ClaimClass) -> ClaimClass:
        if value is not ClaimClass.COMPUTATIONAL:
            raise ValueError("a prediction is a computational result; observations are separate")
        return value


class QuantitativeResult(StrictModel):
    """A number with the information needed to read it."""

    metric: str = Field(min_length=1, max_length=120)
    value: float
    unit: str | None = Field(default=None, max_length=40)
    denominator: int = Field(ge=1, description="How many items, seeds or records the value is over")
    denominator_unit: str = Field(default="items", max_length=60)
    uncertainty: float | None = None
    uncertainty_kind: str | None = Field(
        default=None, pattern="^(std|ci95|conformal_half_width|seed_range|reported_range)$"
    )
    uncertainty_absent_reason: str | None = Field(default=None, max_length=300)
    basis: str = Field(
        default="measured", pattern="^(measured|computed|estimated|reported_in_source)$"
    )
    source_ids: list[str] = Field(default_factory=list)
    run_ids: list[str] = Field(default_factory=list)
    tool: str | None = Field(default=None, max_length=120)
    note: str = ""

    @model_validator(mode="after")
    def _readable(self) -> QuantitativeResult:
        if self.uncertainty is None and not self.uncertainty_absent_reason:
            raise ValueError(
                "a quantitative result needs an uncertainty or a written reason there is none"
            )
        if self.uncertainty is not None and self.uncertainty_kind is None:
            raise ValueError("an uncertainty must say what kind it is")
        if self.basis == "estimated" and not self.note:
            raise ValueError("an estimated value must say what it is estimated from")
        return self


class ArtifactRef(StrictModel):
    """A produced artifact, with its checksum when one exists."""

    kind: str = Field(min_length=1, max_length=60)
    name: str = Field(min_length=1, max_length=300)
    path: str | None = Field(default=None, max_length=1000)
    sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    bytes: int | None = Field(default=None, ge=0)
    produced_by: str | None = Field(default=None, max_length=160)
    run_id: str | None = Field(default=None, max_length=160)
    checksum_absent_reason: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _verifiable(self) -> ArtifactRef:
        if not self.sha256 and not self.checksum_absent_reason:
            raise ValueError("an artifact needs a checksum or a reason there is none")
        return self


class FailedOperation(StrictModel):
    """Something the workflow could not do (and did not pretend to)."""

    stage: WorkflowStage
    operation: str = Field(min_length=1, max_length=200)
    state: OperationState
    reason: str = Field(min_length=1, max_length=500)
    tool: str | None = Field(default=None, max_length=120)
    run_id: str | None = Field(default=None, max_length=160)


class ContradictionNote(StrictModel):
    """A contradiction that stays visible instead of being averaged away."""

    subject: str = Field(min_length=1, max_length=300)
    positions: list[str] = Field(default_factory=list)
    resolution: str | None = Field(default=None, max_length=1000)
    resolved_by: str | None = Field(default=None, max_length=200)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _visible(self) -> ContradictionNote:
        if not self.positions:
            raise ValueError("a contradiction needs at least two positions to be one")
        return self


# ---------------------------------------------------------------------------
# dossier
# ---------------------------------------------------------------------------


class Dossier(StrictModel):
    """The structured research dossier every completed workflow exports."""

    dossier_type: str = "enzyme_x_research_dossier"
    schema_version: str = SCHEMA_VERSION
    dossier_id: str = Field(min_length=1, max_length=80)
    session_id: str = Field(min_length=1, max_length=80)
    iteration: int = Field(ge=1)
    workflow: WorkflowType
    objective: str = Field(min_length=1, max_length=2000)
    scope: Scope
    status: str = Field(default="completed", max_length=40)
    stop_reason: StopReason | None = None
    started_at: str | None = None
    generated_at: str = Field(default_factory=_now)
    software: dict[str, str | None] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    predictions: list[Prediction] = Field(default_factory=list)
    quantitative_results: list[QuantitativeResult] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    failed_operations: list[FailedOperation] = Field(default_factory=list)
    contradictions: list[ContradictionNote] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    #: Run bookkeeping (tasks re-opened, resumes, cancellations) quoted verbatim. Never
    #: mixed into ``limitations``: what the result cannot support is a scientific claim,
    #: how the run was resumed is not.
    operational_notes: list[str] = Field(default_factory=list)
    outstanding_questions: list[str] = Field(default_factory=list)
    recommended_next_experiments: list[str] = Field(default_factory=list)
    approvals: list[ApprovalRequest] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_execution_ids: list[str] = Field(default_factory=list)
    run_ids: list[str] = Field(default_factory=list)
    stage_status: dict[str, str] = Field(default_factory=dict)
    progress: dict[str, Any] = Field(default_factory=dict)
    scorecard: dict[str, Any] = Field(default_factory=dict)
    checksum: str = Field(default="", max_length=64)

    def body(self) -> dict[str, Any]:
        """Everything the checksum covers (i.e. the dossier without its own checksum)."""

        payload = self.model_dump(mode="json")
        payload.pop("checksum", None)
        return payload

    def seal(self) -> Dossier:
        """Return a copy whose checksum matches its body."""

        return self.model_copy(update={"checksum": digest(self.body())})

    def verify(self) -> bool:
        return bool(self.checksum) and self.checksum == digest(self.body())


class DossierExport(StrictModel):
    """Where a dossier was written and how to re-verify it."""

    dossier_id: str
    json_path: str | None = None
    markdown_path: str | None = None
    checksum: str
    bytes: int = 0


# ---------------------------------------------------------------------------
# progress and the decision handed back to EGIR
# ---------------------------------------------------------------------------


class ProgressItem(StrictModel):
    """One concrete thing that changed, classified by what kind of change it is."""

    kind: ProgressKind
    statement: str = Field(min_length=1, max_length=400)
    evidence_ids: list[str] = Field(default_factory=list)
    record_ids: list[str] = Field(default_factory=list)


class ProgressRecord(StrictModel):
    """Per-iteration progress, kept apart by kind rather than lumped into one score."""

    iteration: int = Field(ge=1)
    items: list[ProgressItem] = Field(default_factory=list)
    headline: ProgressKind = ProgressKind.NONE
    scientifically_progressive: bool = False
    research_progress: int = Field(default=0, ge=0)
    new_data: int = Field(default=0, ge=0)
    model_improvement: int = Field(default=0, ge=0)
    documentation: int = Field(default=0, ge=0)
    note: str = ""

    @model_validator(mode="after")
    def _counts_match(self) -> ProgressRecord:
        counts = {
            ProgressKind.RESEARCH_PROGRESS: self.research_progress,
            ProgressKind.NEW_DATA: self.new_data,
            ProgressKind.MODEL_IMPROVEMENT: self.model_improvement,
            ProgressKind.DOCUMENTATION: self.documentation,
        }
        for kind, count in counts.items():
            actual = len([item for item in self.items if item.kind is kind])
            if actual != count:
                raise ValueError(
                    f"{kind.value} count {count} does not match {actual} recorded item(s)"
                )
        return self


class IterationDecision(StrictModel):
    """Continue or stop — always with a reason the dossier can quote."""

    verdict: IterationVerdict
    reason: StopReason | None = None
    rationale: str = Field(default="", max_length=1000)
    next_task: str | None = Field(default=None, max_length=500)
    next_queries: list[str] = Field(default_factory=list)
    plateau_iterations: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)


class IterationOutcome(StrictModel):
    """The typed result the workflow returns to EGIR for one iteration."""

    session_id: str
    iteration: int = Field(ge=1)
    workflow: WorkflowType
    scope: Scope
    stage_status: dict[str, str] = Field(default_factory=dict)
    scorecard: dict[str, Any] = Field(default_factory=dict)
    progress: ProgressRecord
    decision: IterationDecision
    dossier_id: str | None = None
    dossier_checksum: str | None = None
    workforce_run_id: str | None = None
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    budget: IterationBudget = Field(default_factory=IterationBudget)
    approvals: list[ApprovalRequest] = Field(default_factory=list)
    failed_operations: list[FailedOperation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkflowDefinitionView(StrictModel):
    """Read-only description of a workflow type (for the API/CLI catalogue)."""

    key: WorkflowType
    title: str
    question: str
    requires: list[str] = Field(default_factory=list)
    stages: list[WorkflowStage] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    approvals: list[ApprovalKind] = Field(default_factory=list)
    executes_compute: bool = False
    success_criteria: list[str] = Field(default_factory=list)
    dossier_sections: list[str] = Field(default_factory=list)


def integrity_error(message: str, **details: Any) -> DossierIntegrityError:
    """Raise a dossier-integrity refusal carrying machine-readable details."""

    error = DossierIntegrityError(message)
    error.details = details  # type: ignore[attr-defined]
    raise error
