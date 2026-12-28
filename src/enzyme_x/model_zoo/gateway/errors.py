"""Gateway-specific failures.

Each one carries a machine-readable ``reason`` so a scheduler or an agent can
branch on it without parsing prose, and none of them ever embeds an API key:
transport errors are redacted before they reach these classes.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.core.exceptions import EnzymeXError


class GatewayError(EnzymeXError):
    """Base class for model-gateway failures."""

    reason = "gateway_error"

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason or type(self).reason
        self.details = details or {}


class NimNotConfigured(GatewayError):
    """No endpoint or no credential for the requested deployment."""

    reason = "not_configured"


class NimAuthFailed(GatewayError):
    """The credential was rejected (401/403). The key itself is never included."""

    reason = "auth_failed"


class NimUnavailable(GatewayError):
    """The NIM is configured but not ready (health probe failed or 5xx)."""

    reason = "unavailable"


class NimRequestInvalid(GatewayError):
    """The request violates the verified NIM schema (422/400 class failures)."""

    reason = "invalid_request"


class NimResponseInvalid(GatewayError):
    """The NIM answered with a shape the catalog does not describe."""

    reason = "invalid_response"


class NimTimeout(GatewayError):
    """The call exceeded its timeout (or its async poll budget)."""

    reason = "timeout"


class NimCancelled(GatewayError):
    """The caller cancelled the request."""

    reason = "cancelled"


class NimLicenceBlocked(GatewayError):
    """Licence/access terms are conflicting or unresolved and policy blocks use."""

    reason = "licence_blocked"


class NimScopeBlocked(GatewayError):
    """The capability is gated to a declared research scope that is not enabled."""

    reason = "scope_blocked"


class RoutingError(GatewayError):
    """No candidate satisfies the routing policy."""

    reason = "no_route"


__all__ = [
    "GatewayError",
    "NimAuthFailed",
    "NimCancelled",
    "NimLicenceBlocked",
    "NimNotConfigured",
    "NimRequestInvalid",
    "NimResponseInvalid",
    "NimScopeBlocked",
    "NimTimeout",
    "NimUnavailable",
    "RoutingError",
]
