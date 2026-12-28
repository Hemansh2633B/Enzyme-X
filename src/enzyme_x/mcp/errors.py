"""Error hierarchy for the Enzyme-X MCP integration layer.

Every failure that crosses the MCP boundary is one of these: they carry a
machine-readable ``code`` so a client (or our own audit log) can distinguish a
permission problem from a validation problem without parsing prose.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class McpError(Exception):
    """Base class for every MCP-layer failure."""

    code = "mcp_error"

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class McpDependencyMissing(McpError):
    """The optional ``mcp`` extra is not installed."""

    code = "mcp_dependency_missing"


class McpConfigurationError(McpError):
    """Operator configuration is missing, contradictory or unsafe."""

    code = "mcp_configuration_error"


class McpToolNotFound(McpError):
    """No registered tool, resource or prompt matches the request."""

    code = "mcp_tool_not_found"


class McpValidationError(McpError):
    """Arguments failed schema validation before any service code ran."""

    code = "mcp_validation_error"


class McpPermissionDenied(McpError):
    """The caller's role, grants or the policy engine refuse this call."""

    code = "mcp_permission_denied"


class McpApprovalRequired(McpError):
    """The call is a write/submission that needs an EGIR-recorded approval."""

    code = "mcp_approval_required"


class McpRateLimited(McpError):
    """The per-caller rate limit for this tool is exhausted."""

    code = "mcp_rate_limited"


class McpConcurrencyLimited(McpError):
    """Too many concurrent calls for this tool or server."""

    code = "mcp_concurrency_limited"


class McpCircuitOpen(McpError):
    """A failing tool's circuit breaker is open; calls fail fast."""

    code = "mcp_circuit_open"


class McpTimeout(McpError):
    """The tool exceeded its declared timeout."""

    code = "mcp_timeout"


class McpSsrfBlocked(McpError):
    """A network target resolved to a private, loopback or metadata address."""

    code = "mcp_ssrf_blocked"


class McpRemoteServerDisabled(McpError):
    """An external MCP server is not enabled or its tool is not granted."""

    code = "mcp_remote_server_disabled"


class McpAuthenticationRequired(McpError):
    """A remote transport was requested without authentication configured."""

    code = "mcp_authentication_required"


class McpUntrustedContent(McpError):
    """Remote content looked like an instruction; it is kept as data only."""

    code = "mcp_untrusted_content"


__all__ = [
    "McpApprovalRequired",
    "McpAuthenticationRequired",
    "McpCircuitOpen",
    "McpConcurrencyLimited",
    "McpConfigurationError",
    "McpDependencyMissing",
    "McpError",
    "McpPermissionDenied",
    "McpRateLimited",
    "McpRemoteServerDisabled",
    "McpSsrfBlocked",
    "McpTimeout",
    "McpToolNotFound",
    "McpUntrustedContent",
    "McpValidationError",
]
