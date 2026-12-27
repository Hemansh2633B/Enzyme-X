"""Explicit harness error classes.

All harness failures derive from :class:`HarnessError` so callers (CLI, API,
service) can convert them into clean, secret-free messages. Dependency and
policy failures are distinct from scientific-service failures: "the harness
cannot run" and "the science service failed" must never be conflated.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.core.exceptions import EnzymeXError


class HarnessError(EnzymeXError):
    """Base class for execution-harness failures.

    ``context`` is attached for programmatic use; it is never rendered into the
    exception message, so it cannot leak unexpected payloads into logs.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.context: dict[str, Any] = dict(context or {})


class HarnessDependencyMissing(HarnessError):
    """An optional harness dependency (LangGraph, Deep Agents, MCP) is absent."""

    def __init__(self, dependency: str, *, detail: str | None = None) -> None:
        self.dependency = dependency
        message = f"optional dependency {dependency!r} is not installed"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message, {"dependency": dependency})


class HarnessNotConfigured(HarnessError):
    """The requested engine cannot run with the current configuration."""


class HarnessPolicyViolation(HarnessError):
    """A tool call was denied by policy (or required approval that is missing)."""


class HarnessApprovalRequired(HarnessPolicyViolation):
    """A tool call needs an EGIR-recorded human/policy decision first."""


class HarnessBudgetExceeded(HarnessError):
    """A run-level budget (steps, tool calls, wall clock) was exhausted."""


class HarnessToolNotFound(HarnessError):
    """No tool is registered under the requested name."""


class HarnessToolInputInvalid(HarnessError):
    """Tool arguments failed strict validation."""


class HarnessCheckpointError(HarnessError):
    """A checkpoint could not be read, or failed its integrity check."""


class HarnessStateError(HarnessError):
    """An illegal run/step state transition was attempted."""
