"""One registry for every first-party MCP exposure.

Servers register *metadata* here; the executor resolves the declared ``service``
path when the call runs. Registration is validated eagerly (namespacing, unique
names, resolvable service bindings, roles), so a broken exposure fails at
startup instead of at the first agent call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.harness.serialization import to_jsonable
from enzyme_x.mcp.errors import McpConfigurationError, McpToolNotFound
from enzyme_x.mcp.schemas import (
    EgressProfile,
    McpPromptSpec,
    McpResourceSpec,
    McpToolSpec,
    ServerDescriptor,
)


@dataclass(frozen=True)
class ServerOptions:
    """Operator switches that change what is registered."""

    network_enabled: bool = False
    include_write_tools: bool = False
    include_compute_tools: bool = False
    """Heavy or external-tool computation (DSSP, MMseqs2, Foldseek, NIM inference).

    Off by default, like writes. A deployment that already trusts an agent with
    writes is trusted with compute too, so ``include_write_tools`` also enables it;
    the reverse is not true.
    """
    include_staged_writes: bool = True
    """Staged writes (claim staging into a review queue) stay on by default.

    They are reversible and land in ``candidate_claims``, never in scientific
    tables; the call still needs a grant, an authenticated caller and the policy
    engine at execution time. Trusted writes keep needing ``include_write_tools``.
    """


@dataclass
class McpRegistry:
    """Registry of tool/resource/prompt specs across all first-party servers."""

    tool_version: str = "1.0.0"
    options: ServerOptions = field(default_factory=ServerOptions)
    _tools: dict[str, McpToolSpec] = field(default_factory=dict)
    _resources: dict[str, McpResourceSpec] = field(default_factory=dict)
    _prompts: dict[str, McpPromptSpec] = field(default_factory=dict)
    _servers: dict[str, ServerDescriptor] = field(default_factory=dict)

    # -- registration --------------------------------------------------------
    def register_server(self, descriptor: ServerDescriptor) -> ServerDescriptor:
        if descriptor.name in self._servers:
            raise McpConfigurationError(f"server already registered: {descriptor.name!r}")
        self._servers[descriptor.name] = descriptor
        return descriptor

    def register_tool(self, spec: McpToolSpec) -> McpToolSpec:
        if spec.name in self._tools:
            raise McpConfigurationError(f"tool already registered: {spec.name!r}")
        if spec.server not in self._servers:
            raise McpConfigurationError(
                f"tool {spec.name!r} references unknown server {spec.server!r}"
            )
        if (
            spec.network
            and spec.egress is not EgressProfile.PINNED_UPSTREAM
            and not self.options.network_enabled
        ):
            raise McpConfigurationError(
                f"network tool {spec.name!r} registered while network access is disabled"
            )
        staged = (
            spec.harness_risk is ToolRisk.STAGED_WRITE
            and self.options.include_staged_writes
            and spec.egress is not EgressProfile.ARBITRARY_URL
        )
        if spec.permission.value == "compute":
            # Compute is heavy work, not a change to scientific state, so it has its
            # own switch; a deployment trusted with writes is trusted with compute.
            if not self.options.include_compute_tools and not self.options.include_write_tools:
                raise McpConfigurationError(
                    f"compute tool {spec.name!r} registered while compute tools are disabled"
                )
        elif spec.is_write and not self.options.include_write_tools and not staged:
            raise McpConfigurationError(
                f"write tool {spec.name!r} registered while write tools are disabled"
            )
        self._tools[spec.name] = spec
        return spec

    def register_resource(self, spec: McpResourceSpec) -> McpResourceSpec:
        if spec.uri_template in self._resources:
            raise McpConfigurationError(f"resource already registered: {spec.uri_template!r}")
        if spec.server not in self._servers:
            raise McpConfigurationError(
                f"resource {spec.uri_template!r} references unknown server {spec.server!r}"
            )
        if "{" not in spec.uri_template:
            raise McpConfigurationError(f"resource {spec.uri_template!r} must be a URI template")
        self._resources[spec.uri_template] = spec
        return spec

    def register_prompt(self, spec: McpPromptSpec) -> McpPromptSpec:
        if spec.name in self._prompts:
            raise McpConfigurationError(f"prompt already registered: {spec.name!r}")
        if spec.server not in self._servers:
            raise McpConfigurationError(
                f"prompt {spec.name!r} references unknown server {spec.server!r}"
            )
        self._prompts[spec.name] = spec
        return spec

    # -- lookups -------------------------------------------------------------
    def get_tool(self, name: str) -> McpToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise McpToolNotFound(f"unknown MCP tool: {name!r}") from exc

    def get_resource(self, uri_template: str) -> McpResourceSpec:
        try:
            return self._resources[uri_template]
        except KeyError as exc:
            raise McpToolNotFound(f"unknown MCP resource: {uri_template!r}") from exc

    def get_prompt(self, name: str) -> McpPromptSpec:
        try:
            return self._prompts[name]
        except KeyError as exc:
            raise McpToolNotFound(f"unknown MCP prompt: {name!r}") from exc

    def servers(self) -> list[ServerDescriptor]:
        return [self._servers[name] for name in sorted(self._servers)]

    def server(self, name: str) -> ServerDescriptor:
        try:
            return self._servers[name]
        except KeyError as exc:
            raise McpToolNotFound(f"unknown MCP server: {name!r}") from exc

    def tools(self, server: str | None = None) -> list[McpToolSpec]:
        return [
            self._tools[name]
            for name in sorted(self._tools)
            if server is None or self._tools[name].server == server
        ]

    def resources(self, server: str | None = None) -> list[McpResourceSpec]:
        return [
            self._resources[key]
            for key in sorted(self._resources)
            if server is None or self._resources[key].server == server
        ]

    def prompts(self, server: str | None = None) -> list[McpPromptSpec]:
        return [
            self._prompts[name]
            for name in sorted(self._prompts)
            if server is None or self._prompts[name].server == server
        ]

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    # -- introspection -------------------------------------------------------
    def manifest(
        self, server: str | None = None, *, include_schemas: bool = True
    ) -> dict[str, Any]:
        """Secret-free manifest for discovery, docs and the ``inspect`` command."""
        if server is not None:
            descriptor = self.server(server)
            return {
                "server": _server_payload(descriptor),
                "tool_version": self.tool_version,
                "tools": [
                    spec.manifest(include_schemas=include_schemas) for spec in self.tools(server)
                ],
                "resources": [spec.manifest() for spec in self.resources(server)],
                "prompts": [spec.manifest() for spec in self.prompts(server)],
            }
        return {
            "tool_version": self.tool_version,
            "options": {
                "network_enabled": self.options.network_enabled,
                "include_write_tools": self.options.include_write_tools,
                "include_compute_tools": self.options.include_compute_tools,
                "include_staged_writes": self.options.include_staged_writes,
            },
            "servers": [
                {
                    **_server_payload(descriptor),
                    "tools": [spec.name for spec in self.tools(descriptor.name)],
                    "resources": [spec.uri_template for spec in self.resources(descriptor.name)],
                    "prompts": [spec.name for spec in self.prompts(descriptor.name)],
                }
                for descriptor in self.servers()
            ],
        }

    def service_bindings(self) -> list[dict[str, Any]]:
        """Every declared service path, with the kind of exposure using it."""
        bindings = [
            {"kind": "tool", "name": spec.name, "service": spec.service} for spec in self.tools()
        ]
        bindings += [
            {"kind": "resource", "name": spec.uri_template, "service": spec.service}
            for spec in self.resources()
        ]
        bindings += [
            {"kind": "prompt", "name": spec.name, "template": spec.template}
            for spec in self.prompts()
        ]
        return to_jsonable(bindings)

    def verify_bindings(self) -> list[str]:
        """Return a list of problems; empty means every binding resolves."""
        from enzyme_x.mcp.executor import resolve_service

        problems: list[str] = []
        for spec in self.tools():
            try:
                resolve_service(spec.service)
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                problems.append(f"tool {spec.name}: {exc}")
        for resource in self.resources():
            try:
                resolve_service(resource.service)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"resource {resource.uri_template}: {exc}")
        for prompt in self.prompts():
            try:
                resolve_service(prompt.template)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"prompt {prompt.name}: {exc}")
        return problems


def _server_payload(descriptor: ServerDescriptor) -> dict[str, Any]:
    return {
        "name": descriptor.name,
        "title": descriptor.title,
        "description": descriptor.description,
        "instructions": descriptor.instructions,
        "transports": [item.value for item in descriptor.transports],
        "owner": descriptor.owner,
        "limitations": list(descriptor.limitations),
    }


def build_registry(options: ServerOptions | None = None) -> McpRegistry:
    """Assemble every first-party server into one registry."""
    from enzyme_x.mcp.servers import register_all

    registry = McpRegistry(options=options or ServerOptions())
    register_all(registry)
    return registry


def registry_from_settings(settings: Any) -> McpRegistry:
    """Build the registry using the operator's network/write switches."""
    options = ServerOptions(
        network_enabled=bool(getattr(settings, "mcp_network_enabled", False)),
        include_write_tools=bool(getattr(settings, "mcp_enable_write_tools", False)),
        include_compute_tools=bool(getattr(settings, "mcp_enable_compute_tools", False)),
    )
    return build_registry(options)


__all__ = [
    "McpRegistry",
    "ServerOptions",
    "build_registry",
    "registry_from_settings",
]
