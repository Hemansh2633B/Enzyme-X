"""Typed errors for the optional agent harness.

Every failure is explicit: the harness never degrades into "assume it worked".
Callers can distinguish a missing optional dependency (install something) from
an unconfigured provider (configure something) from a policy or budget decision
(change the request or the budget).
"""

from __future__ import annotations

from enzyme_x.core.exceptions import EnzymeXError


class AgentHarnessError(EnzymeXError):
    """Base class for all agent-harness failures."""


class HarnessDependencyMissing(AgentHarnessError):
    """An optional dependency (Deep Agents, LangGraph, a provider SDK) is absent."""

    def __init__(self, dependency: str, *, detail: str = "") -> None:
        self.dependency = dependency
        self.detail = detail
        message = f"optional dependency {dependency!r} is not installed"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class HarnessNotConfigured(AgentHarnessError):
    """The harness is disabled, or a required provider/model alias is unset."""


class HarnessConfigurationError(AgentHarnessError):
    """Configuration is structurally invalid (unknown alias, bad budget, …)."""


class RoutingError(AgentHarnessError):
    """No declared model can satisfy the routing requirements."""


class CapabilityUnknown(AgentHarnessError):
    """A required capability is not declared for the candidate model."""


class BudgetExceeded(AgentHarnessError):
    """A run budget (calls/tokens/cost/tools/steps) is exhausted."""

    def __init__(self, budget: str, *, limit: float | int, used: float | int) -> None:
        self.budget = budget
        self.limit = limit
        self.used = used
        super().__init__(f"{budget} budget exhausted (used {used}, limit {limit})")


class DeadlineExceeded(AgentHarnessError):
    """The task or session wall-clock budget expired."""


class TaskCancelled(AgentHarnessError):
    """The task was cancelled by an operator."""


class DelegationDepthExceeded(AgentHarnessError):
    """A delegated task would exceed the configured delegation depth."""


class TaskNotFound(AgentHarnessError):
    """No harness task exists for the given thread id."""


class InvalidTaskTransition(AgentHarnessError):
    """The requested operation is not legal for the task's current state."""


class CheckpointError(AgentHarnessError):
    """Checkpoint persistence, identity or integrity failed."""


class AdapterExecutionError(AgentHarnessError):
    """The agent adapter raised while executing a task."""


__all__ = [
    "AdapterExecutionError",
    "AgentHarnessError",
    "BudgetExceeded",
    "CapabilityUnknown",
    "CheckpointError",
    "DeadlineExceeded",
    "DelegationDepthExceeded",
    "HarnessConfigurationError",
    "HarnessDependencyMissing",
    "HarnessNotConfigured",
    "InvalidTaskTransition",
    "RoutingError",
    "TaskCancelled",
    "TaskNotFound",
]
