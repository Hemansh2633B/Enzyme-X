"""Enzyme-X MCP integration layer (Milestone 2).

Canonical flow: an Enzyme-X service function is wrapped by a native typed tool,
which the shared registry also exposes as an MCP tool/resource/prompt. There is
one implementation per operation; this package is the exposure platform.

Nothing here imports the ``mcp`` SDK at import time — the core package installs
and runs without the optional extra. Build a server or client to pull it in.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ExternalServerConfig",
    "McpRegistry",
    "NativeToolset",
    "ToolExecutor",
    "build_mcp_server",
    "build_native_toolset",
    "build_registry",
    "build_streamable_http_app",
    "describe_tool",
    "doctor",
    "inspect_server",
    "list_servers",
    "load_external_servers",
    "registry_from_settings",
    "run_stdio",
    "serve",
]

_EXPORTS = {
    "ExternalServerConfig": ("enzyme_x.mcp.client", "ExternalServerConfig"),
    "McpRegistry": ("enzyme_x.mcp.registry", "McpRegistry"),
    "NativeToolset": ("enzyme_x.mcp.native", "NativeToolset"),
    "ToolExecutor": ("enzyme_x.mcp.executor", "ToolExecutor"),
    "build_mcp_server": ("enzyme_x.mcp.transport", "build_mcp_server"),
    "build_native_toolset": ("enzyme_x.mcp.native", "build_native_toolset"),
    "build_registry": ("enzyme_x.mcp.registry", "build_registry"),
    "build_streamable_http_app": ("enzyme_x.mcp.transport", "build_streamable_http_app"),
    "describe_tool": ("enzyme_x.mcp.discovery", "describe_tool"),
    "doctor": ("enzyme_x.mcp.discovery", "doctor"),
    "inspect_server": ("enzyme_x.mcp.discovery", "inspect_server"),
    "list_servers": ("enzyme_x.mcp.discovery", "list_servers"),
    "load_external_servers": ("enzyme_x.mcp.client", "load_external_servers"),
    "registry_from_settings": ("enzyme_x.mcp.registry", "registry_from_settings"),
    "run_stdio": ("enzyme_x.mcp.transport", "run_stdio"),
    "serve": ("enzyme_x.mcp.transport", "serve"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    from importlib import import_module

    return getattr(import_module(module_name), attribute)


def __dir__() -> list[str]:
    return sorted(__all__)
