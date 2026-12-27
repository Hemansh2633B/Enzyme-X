"""Optional agent harness for Enzyme-X (Milestone 1).

Supervisor/worker/critic agent execution over EGIR sessions, with bounded
budgets, checkpointed threads and capability-aware model routing.

Import safety: this package imports no LangGraph, LangChain, Deep Agents,
provider SDK or OpenTelemetry module. Those are imported inside functions and
require the optional ``agents`` (or ``agents-openai``/``agents-anthropic``)
extras. ``import enzyme_x`` and the deterministic EGIR workflow work without
them.

Exposed interface (on the object returned by :func:`create_harness`):

    run_research_task(request) -> TaskResult
    resume_task(thread_id)     -> TaskResult
    cancel_task(thread_id)     -> TaskStatusView
    get_task_status(thread_id) -> TaskStatusView
    stream_events(thread_id)   -> Iterator[HarnessEvent]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type-checking only
    from enzyme_x.agent_harness.config import HarnessConfig
    from enzyme_x.agent_harness.factory import AgentHarness, HarnessDependencies
    from enzyme_x.agent_harness.runtime import AgentHarnessRuntime
    from enzyme_x.agent_harness.schemas import (
        TaskRequest,
        TaskResult,
        TaskStatus,
        TaskStatusView,
    )

__all__ = [
    "AgentHarness",
    "AgentHarnessRuntime",
    "HarnessConfig",
    "HarnessDependencies",
    "TaskRequest",
    "TaskResult",
    "TaskStatus",
    "TaskStatusView",
    "cancel_task",
    "create_harness",
    "get_task_status",
    "reset_default_harness",
    "resume_task",
    "run_research_task",
    "stream_events",
]

_EXPORTS = {
    "AgentHarness": ("enzyme_x.agent_harness.factory", "AgentHarness"),
    "HarnessDependencies": ("enzyme_x.agent_harness.factory", "HarnessDependencies"),
    "AgentHarnessRuntime": ("enzyme_x.agent_harness.runtime", "AgentHarnessRuntime"),
    "HarnessConfig": ("enzyme_x.agent_harness.config", "HarnessConfig"),
    "TaskRequest": ("enzyme_x.agent_harness.schemas", "TaskRequest"),
    "TaskResult": ("enzyme_x.agent_harness.schemas", "TaskResult"),
    "TaskStatus": ("enzyme_x.agent_harness.schemas", "TaskStatus"),
    "TaskStatusView": ("enzyme_x.agent_harness.schemas", "TaskStatusView"),
    "cancel_task": ("enzyme_x.agent_harness.factory", "cancel_task"),
    "create_harness": ("enzyme_x.agent_harness.factory", "create_harness"),
    "get_default_harness": ("enzyme_x.agent_harness.factory", "get_default_harness"),
    "get_task_status": ("enzyme_x.agent_harness.factory", "get_task_status"),
    "reset_default_harness": ("enzyme_x.agent_harness.factory", "reset_default_harness"),
    "resume_task": ("enzyme_x.agent_harness.factory", "resume_task"),
    "run_research_task": ("enzyme_x.agent_harness.factory", "run_research_task"),
    "stream_events": ("enzyme_x.agent_harness.factory", "stream_events"),
}


def __getattr__(name: str) -> Any:
    """Lazy re-exports (keeps ``import enzyme_x.agent_harness`` SDK-free)."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
