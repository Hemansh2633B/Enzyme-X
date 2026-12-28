"""Discovery: what this deployment exposes, how to reach it, and what is wrong.

The CLI (``enzyme-x mcp list|doctor|inspect|describe``) and the tests both use
these functions, so what an operator reads is what the code checked.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enzyme_x.config import Settings, get_settings
from enzyme_x.mcp.auth import (
    auth_settings_from_settings,
    parse_tokens,
    verifier_from_settings,
)
from enzyme_x.mcp.client import load_external_servers
from enzyme_x.mcp.errors import McpError, McpToolNotFound
from enzyme_x.mcp.registry import McpRegistry, registry_from_settings
from enzyme_x.mcp.schemas import McpTransport


def sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("mcp") is not None
    except (ImportError, ValueError):  # pragma: no cover - defensive
        return False


def registry_for(settings: Settings | None = None) -> McpRegistry:
    return registry_from_settings(settings or get_settings())


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def list_servers(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Every first-party server with its transports and exposure counts."""
    effective = settings or get_settings()
    registry = registry_for(effective)
    payload: list[dict[str, Any]] = []
    for descriptor in registry.servers():
        tools = registry.tools(descriptor.name)
        payload.append(
            {
                "name": descriptor.name,
                "title": descriptor.title,
                "description": descriptor.description,
                "transports": [item.value for item in descriptor.transports],
                "tools": len(tools),
                "resources": len(registry.resources(descriptor.name)),
                "prompts": len(registry.prompts(descriptor.name)),
                "record_dependent": any(spec.needs_db for spec in tools),
                "network": any(spec.network for spec in tools),
                "limitations": list(descriptor.limitations),
            }
        )
    return payload


def inspect_server(
    name: str,
    settings: Settings | None = None,
    *,
    include_schemas: bool = True,
) -> dict[str, Any]:
    """Full manifest of one server: tools, resources, prompts and their metadata."""
    registry = registry_for(settings)
    try:
        server = registry.server(name)
    except McpToolNotFound as exc:
        raise McpToolNotFound(
            f"unknown MCP server {name!r}; available: "
            + ", ".join(descriptor.name for descriptor in registry.servers())
        ) from exc
    manifest = registry.manifest(name, include_schemas=include_schemas)
    manifest["auth_required"] = {
        McpTransport.STDIO.value: False,
        McpTransport.STREAMABLE_HTTP.value: True,
    }
    manifest["transports"] = [item.value for item in server.transports]
    return manifest


def describe_tool(tool_name: str, settings: Settings | None = None) -> dict[str, Any]:
    """Manifest of a single tool (secret-free)."""
    registry = registry_for(settings)
    return registry.get_tool(tool_name).manifest()


def doctor(settings: Settings | None = None) -> dict[str, Any]:
    """Pre-flight checks an operator should see before serving anything."""
    effective = settings or get_settings()
    checks: list[Check] = []

    checks.append(
        Check(
            "sdk",
            "ok" if sdk_installed() else "fail",
            "mcp SDK importable"
            if sdk_installed()
            else "mcp is not installed: pip install 'enzyme-x[mcp]'",
        )
    )

    try:
        registry = registry_for(effective)
        problems = registry.verify_bindings()
        checks.append(
            Check(
                "service_bindings",
                "ok" if not problems else "fail",
                f"{len(registry.tools())} tools, {len(registry.resources())} resources, "
                f"{len(registry.prompts())} prompts resolve"
                if not problems
                else "; ".join(problems[:5]),
            )
        )
        checks.append(
            Check(
                "servers",
                "ok" if registry.servers() else "fail",
                f"{len(registry.servers())} first-party servers registered",
            )
        )
        write_tools = [spec.name for spec in registry.tools() if spec.is_write]
        checks.append(
            Check(
                "write_tools",
                "ok" if not write_tools else "warn",
                "no write tools are exposed"
                if not write_tools
                else f"write tools exposed: {', '.join(sorted(write_tools))}",
            )
        )
        network_tools = [spec.name for spec in registry.tools() if spec.network]
        checks.append(
            Check(
                "network",
                "ok" if not network_tools else "warn",
                "network tools disabled"
                if not network_tools
                else f"network tools enabled: {', '.join(sorted(network_tools))}",
            )
        )
    except McpError as exc:
        checks.append(Check("registry", "fail", f"{type(exc).__name__}: {exc}"))
        registry = None

    tokens = parse_tokens(getattr(effective, "mcp_http_tokens", None))
    issuer = getattr(effective, "mcp_http_issuer_url", None)
    resource = getattr(effective, "mcp_http_resource_url", None)
    auth_ready = bool(tokens) and bool(issuer) and bool(resource)
    checks.append(
        Check(
            "http_auth",
            "ok" if auth_ready else "warn",
            "remote transport can start with bearer authentication"
            if auth_ready
            else "remote transport disabled: set ENZYME_X_MCP_HTTP_TOKENS, "
            "ENZYME_X_MCP_HTTP_ISSUER_URL and ENZYME_X_MCP_HTTP_RESOURCE_URL",
        )
    )
    if auth_ready:
        try:
            verifier = verifier_from_settings(effective)
            auth_settings_from_settings(effective)
            checks.append(
                Check(
                    "http_identity",
                    "ok",
                    f"{len(tokens)} bearer token(s) for subjects: "
                    + ", ".join(sorted(verifier.subjects if verifier else [])),
                )
            )
        except McpError as exc:
            checks.append(Check("http_identity", "fail", f"{type(exc).__name__}: {exc}"))

    configured = getattr(effective, "mcp_audit_path", None)
    audit_path = configured or getattr(effective, "resolved_mcp_audit_path", None)
    if audit_path:
        parent = Path(audit_path).parent
        writable = os.access(parent, os.W_OK) if parent.exists() else _can_create(parent)
        source = "" if configured else " (derived from the data directory)"
        checks.append(
            Check(
                "audit",
                "ok" if writable else "fail",
                f"audit log: {Path(audit_path).name} in {parent}{source}"
                if writable
                else f"audit log: {parent} is not writable",
            )
        )
    else:
        checks.append(Check("audit", "warn", "no audit path configured; records are not persisted"))

    external = load_external_servers(getattr(effective, "mcp_external_servers", None))
    if not external:
        checks.append(Check("external_servers", "ok", "no external MCP servers configured"))
    else:
        enabled = sorted(name for name, config in external.items() if config.enabled)
        ungranted = sorted(
            name for name, config in external.items() if config.enabled and not config.allowed_tools
        )
        checks.append(
            Check(
                "external_servers",
                "fail" if ungranted else ("warn" if enabled else "ok"),
                "configured but all disabled"
                if not enabled
                else f"enabled: {', '.join(enabled)}"
                + (f"; enabled without grants: {', '.join(ungranted)}" if ungranted else ""),
            )
        )

    ok = all(check.status != "fail" for check in checks)
    return {
        "ok": ok,
        "checks": [check.to_dict() for check in checks],
        "servers": [descriptor.name for descriptor in (registry.servers() if registry else [])],
    }


def _can_create(path: Path) -> bool:
    ancestor = path
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    return os.access(ancestor, os.W_OK)


def transports_summary() -> dict[str, str]:
    """The two supported transports and their trust model."""
    return {
        McpTransport.STDIO.value: "local process, read-only by default, no authentication",
        McpTransport.STREAMABLE_HTTP.value: (
            "remote, bearer-token authenticated, DNS-rebinding allowlist required"
        ),
    }


__all__ = [
    "Check",
    "describe_tool",
    "doctor",
    "inspect_server",
    "list_servers",
    "registry_for",
    "sdk_installed",
    "transports_summary",
]
