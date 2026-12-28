"""MCP transports: local stdio, and authenticated Streamable HTTP.

Rules enforced here, not in documentation:

* stdio is local and read-only by default (no header, no identity, no writes);
* Streamable HTTP refuses to start without a token verifier and OAuth settings,
  so an unauthenticated remote tool server cannot be exposed by accident;
* the HTTP app's DNS-rebinding allowlist is configured explicitly, because the
  SDK's default only accepts localhost;
* tool results always go out as normalised envelopes (content blocks plus
  structured content), never as raw service dictionaries.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any

from enzyme_x.mcp.auth import StaticTokenVerifier, request_access
from enzyme_x.mcp.errors import McpDependencyMissing, McpValidationError
from enzyme_x.mcp.executor import ToolExecutor, resolve_service
from enzyme_x.mcp.policy import AccessContext, default_access_for_transport
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.results import NormalizedToolResult
from enzyme_x.mcp.schemas import McpTransport

_TEMPLATE_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


@dataclass(frozen=True)
class HttpTransportConfig:
    """Where the Streamable HTTP endpoint listens and who may reach it."""

    host: str = "127.0.0.1"
    port: int = 8000
    path: str = "/mcp"
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()

    def host_allowlist(self) -> list[str]:
        hosts = list(self.allowed_hosts)
        if not hosts:
            hosts = [f"{self.host}:{self.port}", "127.0.0.1", "localhost"]
        return hosts


@dataclass
class ServerRuntime:
    """Everything one built MCP server needs at request time."""

    registry: McpRegistry
    executor: ToolExecutor
    server_name: str
    transport: McpTransport = McpTransport.STDIO
    access: AccessContext = field(default_factory=lambda: default_access_for_transport("stdio"))
    verifier: StaticTokenVerifier | None = None

    def resolve_access(self) -> AccessContext:
        if self.transport is McpTransport.STREAMABLE_HTTP:
            return request_access(self.verifier, self.access)
        return self.access


def _require_sdk() -> None:
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise McpDependencyMissing(
            "mcp", details={"install": "pip install 'enzyme-x[mcp]'"}
        ) from exc


def _annotated(field_info: Any) -> Any:
    """Rebuild a parameter annotation, keeping the model's Field constraints."""
    metadata = tuple(getattr(field_info, "metadata", ()) or ())
    if metadata:
        return Annotated[(field_info.annotation, *metadata)]  # noqa: UP040
    return field_info.annotation


def _tool_function(spec: Any, runtime: ServerRuntime) -> Callable[..., Any]:
    parameters: list[inspect.Parameter] = []
    for name, field_info in spec.input_model.model_fields.items():
        default = (
            inspect.Parameter.empty
            if field_info.is_required()
            else field_info.get_default(call_default_factory=True)
        )
        parameters.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=_annotated(field_info),
            )
        )

    def _call(**kwargs: Any) -> Any:
        result = runtime.executor.execute_tool(spec.name, kwargs, runtime.resolve_access())
        return _to_call_result(result)

    _call.__name__ = spec.name.replace(".", "_").replace("-", "_")
    _call.__qualname__ = _call.__name__
    _call.__doc__ = spec.description
    _call.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters, return_annotation=Any
    )
    _call.__annotations__ = {parameter.name: parameter.annotation for parameter in parameters}
    return _call


def _resource_function(spec: Any, runtime: ServerRuntime) -> Callable[..., Any]:
    variables = _TEMPLATE_RE.findall(spec.uri_template)
    parameters = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=str)
        for name in variables
    ]

    def _read(**kwargs: Any) -> Any:
        result = runtime.executor.read_resource(spec.uri_template, kwargs, runtime.resolve_access())
        if not result.ok:
            from mcp.server.mcpserver.exceptions import ResourceError

            raise ResourceError(result.error or "resource read failed")
        return result.content

    _read.__name__ = spec.name.replace("-", "_").replace(".", "_")
    _read.__qualname__ = _read.__name__
    _read.__doc__ = spec.description
    _read.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    _read.__annotations__ = {parameter.name: parameter.annotation for parameter in parameters}
    return _read


def _prompt_function(spec: Any, runtime: ServerRuntime) -> Callable[..., Any]:
    parameters: list[inspect.Parameter] = []
    for argument in spec.arguments:
        default = inspect.Parameter.empty if argument.required else ""
        parameters.append(
            inspect.Parameter(
                argument.name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=str,
            )
        )

    def _render(**kwargs: Any) -> Any:
        template = resolve_service(spec.template)
        if runtime.access.role not in spec.allowed_roles:
            raise McpValidationError(
                f"role {runtime.access.role!r} may not use prompt {spec.name!r}"
            )
        provided = {key: value for key, value in kwargs.items() if value != ""}
        return template(**provided)

    _render.__name__ = spec.name.replace("-", "_").replace(".", "_")
    _render.__qualname__ = _render.__name__
    _render.__doc__ = spec.description
    _render.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    _render.__annotations__ = {parameter.name: parameter.annotation for parameter in parameters}
    return _render


def _to_call_result(result: NormalizedToolResult) -> Any:
    """One normalised envelope becomes one typed MCP tool result."""
    import json

    from mcp_types import CallToolResult, TextContent

    payload = result.to_payload()
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=payload,
        is_error=not result.ok,
    )


def build_mcp_server(
    server_name: str,
    *,
    registry: McpRegistry,
    executor: ToolExecutor,
    transport: McpTransport = McpTransport.STDIO,
    access: AccessContext | None = None,
    verifier: StaticTokenVerifier | None = None,
    auth_settings: Any | None = None,
) -> Any:
    """Build the SDK server object for one first-party server."""
    _require_sdk()
    from mcp.server.mcpserver import MCPServer

    descriptor = registry.server(server_name)
    runtime = ServerRuntime(
        registry=registry,
        executor=executor,
        server_name=server_name,
        transport=transport,
        access=access or default_access_for_transport(transport.value),
        verifier=verifier,
    )
    server = MCPServer(
        name=f"enzyme-x-{descriptor.name}",
        title=descriptor.title,
        description=descriptor.description,
        instructions=descriptor.instructions,
        version=registry.tool_version,
        token_verifier=verifier,
        auth=auth_settings,
    )
    if transport is McpTransport.STREAMABLE_HTTP and (verifier is None or auth_settings is None):
        from enzyme_x.mcp.errors import McpAuthenticationRequired

        raise McpAuthenticationRequired(
            "refusing to build a remote MCP server without a token verifier and OAuth settings"
        )
    for spec in registry.tools(server_name):
        server.add_tool(
            _tool_function(spec, runtime),
            name=spec.name,
            title=spec.name,
            description=spec.description,
            meta={
                "enzyme_x/permission": spec.permission.value,
                "enzyme_x/intensity": spec.intensity.value,
                "enzyme_x/tool_version": spec.tool_version,
                "enzyme_x/data_classification": spec.data_classification.value,
                "enzyme_x/approval_required": spec.approval_required,
                "enzyme_x/allowed_roles": sorted(spec.allowed_roles),
            },
        )
    for resource_spec in registry.resources(server_name):
        # The decorator is the supported path for URI templates (it decides
        # template vs static from the URI and validates parameter names).
        server.resource(
            resource_spec.uri_template,
            name=resource_spec.name,
            description=resource_spec.description,
            mime_type=resource_spec.mime_type,
        )(_resource_function(resource_spec, runtime))
    for prompt_spec in registry.prompts(server_name):
        server.add_prompt(_prompt_adapter(prompt_spec, runtime))
    return server


def _prompt_adapter(spec: Any, runtime: ServerRuntime) -> Any:
    from mcp.server.mcpserver.prompts import Prompt

    return Prompt.from_function(
        _prompt_function(spec, runtime),
        name=spec.name,
        description=spec.description,
    )


def run_stdio(
    server_name: str,
    *,
    registry: McpRegistry,
    executor: ToolExecutor,
    access: AccessContext | None = None,
) -> None:  # pragma: no cover - process entry point
    server = build_mcp_server(
        server_name,
        registry=registry,
        executor=executor,
        transport=McpTransport.STDIO,
        access=access or default_access_for_transport("stdio"),
    )
    server.run("stdio")


def build_streamable_http_app(
    server_name: str,
    *,
    registry: McpRegistry,
    executor: ToolExecutor,
    config: HttpTransportConfig | None = None,
    verifier: StaticTokenVerifier | None = None,
    auth_settings: Any | None = None,
) -> Any:
    """Starlette app for the authenticated Streamable HTTP transport."""
    _require_sdk()
    if verifier is None or auth_settings is None:
        from enzyme_x.mcp.errors import McpAuthenticationRequired

        raise McpAuthenticationRequired(
            "remote MCP transports require authentication: configure "
            "ENZYME_X_MCP_HTTP_TOKENS, ENZYME_X_MCP_HTTP_ISSUER_URL and "
            "ENZYME_X_MCP_HTTP_RESOURCE_URL"
        )
    from mcp.server.transport_security import TransportSecuritySettings

    settings = config or HttpTransportConfig()
    server = build_mcp_server(
        server_name,
        registry=registry,
        executor=executor,
        transport=McpTransport.STREAMABLE_HTTP,
        access=default_access_for_transport("streamable-http"),
        verifier=verifier,
        auth_settings=auth_settings,
    )
    return server.streamable_http_app(
        streamable_http_path=settings.path,
        transport_security=TransportSecuritySettings(
            allowed_hosts=settings.host_allowlist(),
            allowed_origins=list(settings.allowed_origins),
        ),
    )


def serve(
    server_name: str,
    *,
    registry: McpRegistry,
    executor: ToolExecutor,
    transport: McpTransport = McpTransport.STDIO,
    config: HttpTransportConfig | None = None,
    verifier: StaticTokenVerifier | None = None,
    auth_settings: Any | None = None,
) -> None:  # pragma: no cover - process entry point
    """Run one server over the requested transport (blocking)."""
    if transport is McpTransport.STDIO:
        run_stdio(server_name, registry=registry, executor=executor)
        return
    import uvicorn

    app = build_streamable_http_app(
        server_name,
        registry=registry,
        executor=executor,
        config=config,
        verifier=verifier,
        auth_settings=auth_settings,
    )
    settings = config or HttpTransportConfig()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


def resource_uris(registry: McpRegistry, server_name: str) -> Mapping[str, str]:
    """Advertised resource templates for a server (used by discovery output)."""
    return {spec.uri_template: spec.name for spec in registry.resources(server_name)}


__all__ = [
    "HttpTransportConfig",
    "ServerRuntime",
    "build_mcp_server",
    "build_streamable_http_app",
    "resource_uris",
    "run_stdio",
    "serve",
]
