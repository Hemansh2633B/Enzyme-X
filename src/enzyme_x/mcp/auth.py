"""Authentication for the remote (Streamable HTTP) MCP transport.

Deployment model: Enzyme-X is an OAuth 2.1 *resource server*. It never issues
tokens; it verifies a bearer token on each HTTP request and maps it to an agent
role, scopes and explicit tool grants. The default is deny — with no tokens
configured, no remote transport can be started at all.

Static tokens (``ENZYME_X_MCP_HTTP_TOKENS``) exist for trusted deployments and
tests; the verifier protocol is the same one an introspection verifier would
implement, so swapping in a real identity provider is a constructor change.
"""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from typing import Any

from enzyme_x.core.security import redact_secrets
from enzyme_x.mcp.errors import McpAuthenticationRequired, McpConfigurationError
from enzyme_x.mcp.policy import AccessContext
from enzyme_x.mcp.schemas import AGENT_ROLES

MIN_TOKEN_LENGTH = 16


@dataclass(frozen=True)
class StaticToken:
    """One configured bearer token's identity and authority."""

    token: str
    subject: str
    role: str = "worker"
    scopes: frozenset[str] = frozenset()
    grants: frozenset[str] = frozenset()

    def access(self, *, transport: str = "streamable-http") -> AccessContext:
        return AccessContext(
            actor=self.subject,
            role=self.role,
            authenticated=True,
            scopes=self.scopes,
            grants=self.grants,
            transport=transport,
        )

    def describe(self) -> dict[str, Any]:
        """Secret-free summary: the token value never appears."""
        return {
            "subject": self.subject,
            "role": self.role,
            "scopes": sorted(self.scopes),
            "grants": sorted(self.grants),
        }


def parse_tokens(raw: str | None) -> dict[str, StaticToken]:
    """Parse the configured token map; refuses weak or malformed entries."""
    if not raw or not raw.strip():
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise McpConfigurationError(f"ENZYME_X_MCP_HTTP_TOKENS is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise McpConfigurationError("ENZYME_X_MCP_HTTP_TOKENS must be a JSON object")
    tokens: dict[str, StaticToken] = {}
    for token, spec in payload.items():
        if not isinstance(token, str) or len(token) < MIN_TOKEN_LENGTH:
            raise McpConfigurationError(
                f"every MCP bearer token must be a string of at least {MIN_TOKEN_LENGTH} characters"
            )
        if not isinstance(spec, dict):
            raise McpConfigurationError(f"token entry {redact_secrets(token)} must be an object")
        subject = str(spec.get("subject") or "").strip()
        if not subject:
            raise McpConfigurationError(f"token entry {redact_secrets(token)} needs a 'subject'")
        role = str(spec.get("role") or "worker")
        if role not in AGENT_ROLES:
            raise McpConfigurationError(
                f"token subject {subject!r} has unknown role {role!r}; "
                f"expected one of {sorted(AGENT_ROLES)}"
            )
        scopes = frozenset(str(scope) for scope in spec.get("scopes") or ())
        grants = frozenset(str(grant) for grant in spec.get("grants") or ())
        tokens[token] = StaticToken(
            token=token,
            subject=subject,
            role=role,
            scopes=scopes,
            grants=grants,
        )
    return tokens


class StaticTokenVerifier:
    """Compare a presented bearer token against the configured set."""

    def __init__(self, tokens: dict[str, StaticToken], *, resource: str | None = None) -> None:
        if not tokens:
            raise McpAuthenticationRequired(
                "no MCP bearer tokens configured; refusing to start a remote transport"
            )
        self._tokens = dict(tokens)
        self.resource = resource

    @property
    def subjects(self) -> list[str]:
        return sorted({entry.subject for entry in self._tokens.values()})

    def access_for_token(self, token: str) -> StaticToken | None:
        for candidate, entry in self._tokens.items():
            if hmac.compare_digest(candidate, token):
                return entry
        return None

    async def verify_token(self, token: str) -> Any:
        """MCP ``TokenVerifier`` protocol: return an AccessToken or ``None``."""
        entry = self.access_for_token(token)
        if entry is None:
            return None
        from mcp.server.auth.provider import AccessToken

        return AccessToken(
            token=token,
            client_id=entry.subject,
            scopes=sorted(entry.scopes),
            resource=self.resource,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "configured": True,
            "subjects": self.subjects,
            "tokens": len(self._tokens),
        }


def verifier_from_settings(settings: Any) -> StaticTokenVerifier | None:
    """Build a verifier if (and only if) tokens are configured."""
    tokens = parse_tokens(getattr(settings, "mcp_http_tokens", None))
    if not tokens:
        return None
    return StaticTokenVerifier(tokens, resource=getattr(settings, "mcp_http_resource_url", None))


def auth_settings_from_settings(settings: Any) -> Any:
    """Build the SDK ``AuthSettings`` for the HTTP transport (requires config)."""
    issuer = getattr(settings, "mcp_http_issuer_url", None)
    resource = getattr(settings, "mcp_http_resource_url", None)
    if not issuer or not resource:
        raise McpAuthenticationRequired(
            "remote MCP requires ENZYME_X_MCP_HTTP_ISSUER_URL and "
            "ENZYME_X_MCP_HTTP_RESOURCE_URL so clients can discover the authorization "
            "server; refusing to start an unauthenticated remote transport"
        )
    from mcp.server.auth.settings import AuthSettings
    from pydantic import AnyHttpUrl

    scopes = [
        scope.strip()
        for scope in str(getattr(settings, "mcp_http_scopes", "") or "").split(",")
        if scope.strip()
    ]
    return AuthSettings(
        issuer_url=AnyHttpUrl(str(issuer)),
        resource_server_url=AnyHttpUrl(str(resource)),
        required_scopes=scopes or None,
        validate_token_resource=True,
    )


def request_access(verifier: StaticTokenVerifier | None, fallback: AccessContext) -> AccessContext:
    """Resolve the caller's identity for the current request.

    Over HTTP the bearer middleware has already authenticated the request, so the
    verified token's identity is used. Over stdio there is no header: the fixed
    local access context applies (read-only by default).
    """
    if verifier is None:
        return fallback
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ModuleNotFoundError:  # pragma: no cover - SDK always present in HTTP mode
        return fallback
    token = get_access_token()
    if token is None:
        return fallback
    entry = verifier.access_for_token(token.token)
    if entry is None:  # pragma: no cover - middleware already verified the token
        return fallback
    return entry.access()


__all__ = [
    "MIN_TOKEN_LENGTH",
    "StaticToken",
    "StaticTokenVerifier",
    "auth_settings_from_settings",
    "parse_tokens",
    "request_access",
    "verifier_from_settings",
]
