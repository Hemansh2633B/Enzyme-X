"""Strict schemas for the agent harness (Pydantic v2, ``extra="forbid"``).

These models describe *execution*: task requests, routing decisions, usage,
events and results. They never describe scientific conclusions; nothing here can
be persisted into an EGIR claim/experiment table.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enzyme_x.agent_harness.exceptions import HarnessConfigurationError


def utcnow() -> datetime:
    return datetime.now(UTC)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentRole(str, Enum):
    SUPERVISOR = "supervisor"
    WORKER = "worker"
    CRITIC = "critic"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    BUDGET_EXHAUSTED = "budget_exhausted"

    @property
    def terminal(self) -> bool:
        return self in {
            TaskStatus.COMPLETED,
            TaskStatus.CANCELLED,
        }

    @property
    def resumable(self) -> bool:
        return self in {
            TaskStatus.PAUSED,
            TaskStatus.FAILED,
            TaskStatus.TIMED_OUT,
            TaskStatus.BUDGET_EXHAUSTED,
        }


class EventType(str, Enum):
    TASK_CREATED = "task_created"
    TASK_QUEUED = "task_queued"
    ROUTE_DECIDED = "route_decided"
    TASK_STARTED = "task_started"
    MODEL_CALL_STARTED = "model_call_started"
    MODEL_CALL_FINISHED = "model_call_finished"
    TOOL_CALL = "tool_call"
    DELEGATED = "delegated"
    CHECKPOINT_SAVED = "checkpoint_saved"
    RETRY_SCHEDULED = "retry_scheduled"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    TASK_PAUSED = "task_paused"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_RESUMED = "task_resumed"


class HarnessEvent(StrictModel):
    """One structured runtime event (already redacted before construction)."""

    task_id: str
    thread_id: str
    sequence: int = Field(ge=0)
    event_type: EventType
    created_at: datetime = Field(default_factory=utcnow)
    role: AgentRole | None = None
    severity: str = "info"
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class CapabilitySet(StrictModel):
    """Declared model capabilities. ``None`` means unknown — never assumed."""

    supports_tools: bool | None = None
    supports_structured_output: bool | None = None
    supports_streaming: bool | None = None
    context_window: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    cost_per_1k_input_tokens: float | None = Field(default=None, ge=0.0)
    cost_per_1k_output_tokens: float | None = Field(default=None, ge=0.0)

    def satisfies(self, requirement: CapabilityRequirement) -> tuple[bool, list[str]]:
        """Return ``(ok, reasons)``; unknown capabilities never satisfy a need."""
        reasons: list[str] = []
        if requirement.supports_tools and self.supports_tools is not True:
            reasons.append("tools_unsupported" if self.supports_tools is False else "tools_unknown")
        if requirement.supports_structured_output and self.supports_structured_output is not True:
            reasons.append(
                "structured_output_unsupported"
                if self.supports_structured_output is False
                else "structured_output_unknown"
            )
        if requirement.min_context_tokens is not None:
            if self.context_window is None:
                reasons.append("context_window_unknown")
            elif self.context_window < requirement.min_context_tokens:
                reasons.append(
                    f"context_window_too_small({self.context_window}<"
                    f"{requirement.min_context_tokens})"
                )
        return (not reasons, reasons)

    def estimate_cost_usd(self, *, input_tokens: int, output_tokens: int) -> float | None:
        if self.cost_per_1k_input_tokens is None or self.cost_per_1k_output_tokens is None:
            return None
        return (
            input_tokens / 1000.0 * self.cost_per_1k_input_tokens
            + output_tokens / 1000.0 * self.cost_per_1k_output_tokens
        )


class CapabilityRequirement(StrictModel):
    supports_tools: bool = False
    supports_structured_output: bool = False
    min_context_tokens: int | None = Field(default=None, ge=1)


class ModelSelection(StrictModel):
    """A resolved provider/model alias pair with declared capabilities."""

    role: AgentRole
    provider: str
    model_alias: str
    model_id: str | None = None
    capabilities: CapabilitySet = Field(default_factory=CapabilitySet)
    available: bool = False
    availability_reason: str = ""
    is_fake: bool = False

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model_alias}"


class RouteDecision(StrictModel):
    """Outcome of capability-aware routing, persisted with its rationale."""

    role: AgentRole
    selected: ModelSelection | None = None
    rationale: list[str] = Field(default_factory=list)
    rejected: list[dict[str, Any]] = Field(default_factory=list)
    policy: dict[str, Any] = Field(default_factory=dict)
    decided_at: datetime = Field(default_factory=utcnow)

    @property
    def routed(self) -> bool:
        return self.selected is not None

    def summary(self) -> str:
        if self.selected is None:
            return f"{self.role.value}: no eligible model ({'; '.join(self.rationale)})"
        return f"{self.role.value} -> {self.selected.label}"


class UsageReport(StrictModel):
    """Metered runtime usage. Counts only what the adapter actually reports."""

    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    wall_seconds: float = Field(default=0.0, ge=0.0)
    delegated_tasks: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    cost_unknown_calls: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class BudgetSnapshot(StrictModel):
    """Remaining budget handed to the router and to adapters."""

    max_model_calls: int = Field(ge=0)
    max_tool_calls: int = Field(ge=0)
    max_tokens: int = Field(ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    remaining_seconds: float | None = None

    @classmethod
    def from_limits(cls, limits: Any, usage: UsageReport, *, remaining: float | None) -> Any:
        return cls(
            max_model_calls=max(0, limits.max_model_calls - usage.model_calls),
            max_tool_calls=max(0, limits.max_tool_calls - usage.tool_calls),
            max_tokens=max(0, limits.max_tokens - usage.total_tokens),
            max_cost_usd=(
                None
                if limits.max_cost_usd is None
                else max(0.0, limits.max_cost_usd - usage.cost_usd)
            ),
            remaining_seconds=remaining,
        )


class TaskRequest(StrictModel):
    """A bounded unit of agent work attached to an existing EGIR session."""

    session_id: str = Field(min_length=1, max_length=64)
    iteration_id: str | None = Field(default=None, max_length=64)
    research_task_id: str | None = Field(default=None, max_length=64)
    parent_thread_id: str | None = Field(default=None, max_length=200)
    objective: str = Field(min_length=1, max_length=2000)
    task_type: str = Field(default="research", max_length=100)
    instructions: str = Field(default="", max_length=20000)
    payload: dict[str, Any] = Field(default_factory=dict)
    role: AgentRole = AgentRole.SUPERVISOR
    correlation_id: str | None = Field(default=None, max_length=100)
    actor: str = Field(default="harness", max_length=100)

    @field_validator("objective", "instructions")
    @classmethod
    def _no_blank_objective(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class TaskResult(StrictModel):
    """What a run returns. ``output`` is model text, never a scientific record."""

    task_id: str
    thread_id: str
    status: TaskStatus
    role: AgentRole
    route: RouteDecision
    output: str | None = None
    limitations: list[str] = Field(default_factory=list)
    usage: UsageReport = Field(default_factory=UsageReport)
    checkpoint_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    error_class: str | None = None
    resumed: bool = False
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def ok(self) -> bool:
        return self.status is TaskStatus.COMPLETED


class TaskStatusView(StrictModel):
    """Read model for ``get_task_status``."""

    task_id: str
    thread_id: str
    session_id: str
    iteration_id: str | None = None
    research_task_id: str | None = None
    parent_thread_id: str | None = None
    role: AgentRole
    task_type: str
    status: TaskStatus
    objective: str
    engine: str
    route: RouteDecision | None = None
    usage: UsageReport = Field(default_factory=UsageReport)
    checkpoint_ids: list[str] = Field(default_factory=list)
    last_event_sequence: int = 0
    error: str | None = None
    error_class: str | None = None
    delegation_depth: int = 0
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class AdapterOutcome(StrictModel):
    """Result an :class:`AgentAdapter` returns for one invocation."""

    text: str = ""
    usage: UsageReport = Field(default_factory=UsageReport)
    checkpoint_id: str | None = None
    paused: bool = False
    pause_reason: str | None = None
    adapter_state: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class AdapterChunk(StrictModel):
    """One streamed adapter chunk (used by ``stream_events`` consumers)."""

    text: str = ""
    event: EventType | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(StrictModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str


class ModelRequest(StrictModel):
    """Message list + generation parameters for one model call."""

    messages: list[ChatMessage]
    temperature: float = 0.0
    max_output_tokens: int | None = Field(default=None, ge=1)
    thread_id: str | None = None


class ModelResponse(StrictModel):
    text: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    model_id: str | None = None
    finish_reason: str = "stop"


class CheckpointIdentity(StrictModel):
    """Bidirectional mapping between a LangGraph thread and EGIR identity."""

    session_id: str
    task_id: str
    iteration_id: str | None = None

    def thread_id(self) -> str:
        iteration = self.iteration_id or "-"
        thread = f"egir:{self.session_id}:{iteration}:{self.task_id}"
        if len(thread) > 200:
            raise HarnessConfigurationError("thread id would exceed 200 characters")
        return thread


__all__ = [
    "AdapterChunk",
    "AdapterOutcome",
    "AgentRole",
    "BudgetSnapshot",
    "CapabilityRequirement",
    "CapabilitySet",
    "ChatMessage",
    "CheckpointIdentity",
    "EventType",
    "HarnessEvent",
    "ModelRequest",
    "ModelResponse",
    "ModelSelection",
    "RouteDecision",
    "StrictModel",
    "TaskRequest",
    "TaskResult",
    "TaskStatus",
    "TaskStatusView",
    "UsageReport",
    "utcnow",
]
