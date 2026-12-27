"""Typed contracts for the execution harness (Pydantic v2, strict).

These models are the harness vocabulary shared by the service, engines, CLI,
API, MCP adapter and tests. They deliberately contain **no** scientific
entities: scientific state lives in EGIR (``research_*``) and Phase 1–3 tables.
A harness record may only *reference* those rows by id.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enzyme_x.core.enums import EvidenceType


class StrictModel(BaseModel):
    """Base model: unknown fields are rejected everywhere."""

    model_config = ConfigDict(extra="forbid")


class HarnessEngine(str, Enum):
    """Execution engine that drove (or will drive) a run."""

    DETERMINISTIC = "deterministic"
    LANGGRAPH = "langgraph"
    DEEP_AGENT = "deep_agent"


class ToolRisk(str, Enum):
    """Risk class of a tool call — the primary policy input."""

    READ_ONLY = "read_only"
    STAGED_WRITE = "staged_write"
    GOVERNANCE_GATED = "governance_gated"
    EXPENSIVE_COMPUTE = "expensive_compute"
    EXTERNAL_SUBMISSION = "external_submission"
    DESTRUCTIVE = "destructive"


class HarnessRunState(str, Enum):
    CREATED = "created"
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    PAUSED = "paused"
    COMPLETED = "completed"
    COMPLETED_WITH_LIMITATIONS = "completed_with_limitations"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BUDGET_EXHAUSTED = "budget_exhausted"


TERMINAL_RUN_STATES = frozenset(
    {
        HarnessRunState.COMPLETED,
        HarnessRunState.COMPLETED_WITH_LIMITATIONS,
        HarnessRunState.FAILED,
        HarnessRunState.CANCELLED,
    }
)


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    AWAITING_APPROVAL = "awaiting_approval"


class ToolOutcomeStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    AWAITING_APPROVAL = "awaiting_approval"
    UNAVAILABLE = "unavailable"


class GateDecision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


class ArtifactRef(StrictModel):
    """Reference to a persisted artifact produced by a tool call."""

    name: str
    sha256: str | None = None
    bytes: int | None = None
    location: str | None = None
    description: str | None = None


class Provenance(StrictModel):
    """Audit record for one tool invocation.

    Everything a reviewer needs to re-run or contest the result: which service
    produced it, which parameters were used, what was read/written, and what
    the result may be used as evidence for.
    """

    execution_id: str
    run_id: str
    session_id: str
    step_key: str | None = None
    tool: str
    tool_version: str = "1.0.0"
    service: str
    service_version: str = "1.0.0"
    evidence_class: EvidenceType = EvidenceType.UNKNOWN
    parameters: dict[str, Any] = Field(default_factory=dict)
    input_checksum: str
    output_checksum: str | None = None
    started_at: datetime
    finished_at: datetime
    duration_ms: int = 0
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    engine: HarnessEngine | None = None
    note: str | None = None


class HarnessBudget(StrictModel):
    """Hard limits for one run (mirrors EGIR session budgets where relevant)."""

    max_steps: int = Field(default=20, ge=1, le=200)
    max_tool_calls: int = Field(default=40, ge=1, le=400)
    max_seconds: float = Field(default=600.0, gt=0, le=86_400)
    max_retries_per_step: int = Field(default=1, ge=0, le=5)


class BudgetUsage(StrictModel):
    steps: int = 0
    tool_calls: int = 0
    seconds: float = 0.0
    retries: int = 0


class HarnessRunOptions(StrictModel):
    """Run-level switches that shape the deterministic plan."""

    include_literature: bool = False
    include_model_status: bool = True
    max_questions: int = Field(default=3, ge=1, le=10)
    max_claims_to_verify: int = Field(default=5, ge=1, le=10)
    max_publications: int = Field(default=5, ge=1, le=25)


class HarnessStepSpec(StrictModel):
    """One declared unit of work in a plan."""

    step_key: str = Field(min_length=1, max_length=120)
    tool: str = Field(min_length=1, max_length=120)
    purpose: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    required: bool = True
    max_retries: int | None = Field(default=None, ge=0, le=5)

    @field_validator("step_key")
    @classmethod
    def _key_pattern(cls, value: str) -> str:
        if not value.replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise ValueError("step_key must be alphanumeric plus '-', '_' or '.'")
        return value


class HarnessPlan(StrictModel):
    planner: str
    planner_version: str
    rationale: str = ""
    steps: list[HarnessStepSpec] = Field(default_factory=list)
    derived_from: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class ToolDescriptor(StrictModel):
    """Public, serialisable description of a registered tool."""

    name: str
    summary: str
    risk: ToolRisk
    service: str
    service_version: str
    tool_version: str
    evidence_class: EvidenceType
    requires_approval_by_default: bool
    network: bool
    scopes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    requires: list[str] = Field(default_factory=list)


class ToolOutcome(StrictModel):
    tool: str
    status: ToolOutcomeStatus
    gate: GateDecision
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    error_class: str | None = None
    provenance: Provenance | None = None
    requirements: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == ToolOutcomeStatus.COMPLETED


class StepExecution(StrictModel):
    """Result of running one plan step (engine-level, persisted as a row)."""

    step_key: str
    tool: str
    status: StepStatus
    attempts: int = 0
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    error_class: str | None = None
    requirements: list[str] = Field(default_factory=list)
    provenance: Provenance | None = None
    gate: GateDecision | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class HarnessExecutionResult(StrictModel):
    """Outcome of an engine execution pass."""

    run_id: str
    state: HarnessRunState
    plan: HarnessPlan | None = None
    steps: list[StepExecution] = Field(default_factory=list)
    budget_usage: BudgetUsage = Field(default_factory=BudgetUsage)
    pending_step: str | None = None
    pending_reason: str | None = None
    error: str | None = None
    engine: HarnessEngine = HarnessEngine.DETERMINISTIC
    summary: str | None = None
    limitations: list[str] = Field(default_factory=list)


class CheckpointRecord(StrictModel):
    """Run-level checkpoint (see ``harness/checkpoint.py``)."""

    run_id: str
    sequence: int = Field(ge=0)
    engine: HarnessEngine
    state: HarnessRunState
    step_index: int = 0
    completed_steps: list[str] = Field(default_factory=list)
    budget_usage: BudgetUsage = Field(default_factory=BudgetUsage)
    pending_step: str | None = None
    payload_checksum: str
    created_at: datetime
    engine_state: dict[str, Any] = Field(default_factory=dict)


class HarnessRunView(StrictModel):
    """Read model returned by the service/API/CLI."""

    run_id: str
    session_id: str
    iteration_id: str | None = None
    objective: str
    engine: HarnessEngine
    state: HarnessRunState
    plan: HarnessPlan | None = None
    budget: HarnessBudget
    budget_usage: BudgetUsage
    options: HarnessRunOptions = Field(default_factory=HarnessRunOptions)
    steps: list[StepExecution] = Field(default_factory=list)
    invocations: list[Provenance] = Field(default_factory=list)
    pending_step: str | None = None
    pending_reason: str | None = None
    error: str | None = None
    summary: str | None = None
    thread_id: str
    checkpoint_sequence: int = 0
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    limitations: list[str] = Field(default_factory=list)


class EngineCapability(StrictModel):
    engine: HarnessEngine
    available: bool
    detail: str
    packages: dict[str, str | None] = Field(default_factory=dict)
    requires: list[str] = Field(default_factory=list)


class HarnessCapabilities(StrictModel):
    engines: list[EngineCapability]
    tools: list[ToolDescriptor]
    checkpoint_store: str
    mcp_available: bool
    policy: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
