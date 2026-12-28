"""MCP registry: metadata completeness, one service per operation, discovery.

No SDK is required for these tests — the registry is metadata, and metadata is
what discovery, docs and the audit trail rely on.
"""

from __future__ import annotations

import pytest

from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.errors import McpConfigurationError, McpToolNotFound
from enzyme_x.mcp.executor import resolve_service
from enzyme_x.mcp.prompts import GUARDRAILS
from enzyme_x.mcp.registry import McpRegistry, ServerOptions, build_registry
from enzyme_x.mcp.schemas import (
    DataClassification,
    EgressProfile,
    McpPromptSpec,
    McpResourceSpec,
    McpToolSpec,
    PermissionClass,
    PromptArgument,
    ProvenanceLevel,
    ServerDescriptor,
)
from enzyme_x.mcp.servers import SERVER_NAMES
from enzyme_x.mcp.servers.outputs import HpcJobsOutput
from enzyme_x.mcp.services import IdentifierArgs, LimitArgs

EXPECTED_SERVERS = {
    "literature",
    "web",
    "protein",
    "protein_ops",
    "models",
    "ml",
    "hpc",
    "evidence",
    "workforce",
}


def test_every_first_party_server_is_registered() -> None:
    registry = build_registry()
    assert {descriptor.name for descriptor in registry.servers()} == EXPECTED_SERVERS
    assert set(SERVER_NAMES) == EXPECTED_SERVERS


def test_manifest_carries_required_metadata_for_every_tool() -> None:
    registry = build_registry()
    assert registry.tools(), "no tools registered"
    for spec in registry.tools():
        manifest = spec.manifest()
        assert manifest["name"].startswith(spec.server + ".")
        assert manifest["tool_version"]
        assert manifest["description"]
        assert manifest["service"].startswith("enzyme_x.")
        assert manifest["permission"] in {item.value for item in PermissionClass}
        assert manifest["intensity"] in {"light", "moderate", "heavy"}
        assert manifest["timeout_seconds"] > 0
        assert manifest["data_classification"] in {item.value for item in DataClassification}
        assert manifest["provenance"] in {item.value for item in ProvenanceLevel}
        assert isinstance(manifest["approval_required"], bool)
        assert manifest["allowed_roles"]
        assert set(manifest["allowed_roles"]) <= {"supervisor", "worker", "critic"}
        assert manifest["input_schema"]["type"] == "object"
        assert manifest["output_schema"]["type"] == "object"
        assert "api_key" not in str(manifest).lower()


def test_every_service_binding_resolves_to_a_callable() -> None:
    registry = build_registry()
    assert registry.verify_bindings() == []
    for spec in registry.tools():
        assert callable(resolve_service(spec.service))
    for resource in registry.resources():
        assert callable(resolve_service(resource.service))
    for prompt in registry.prompts():
        assert callable(resolve_service(prompt.template))


def test_resources_and_prompts_cover_the_required_kinds() -> None:
    registry = build_registry()
    templates = {spec.uri_template for spec in registry.resources()}
    assert "enzyme-x://protein/{identifier}" in templates
    assert "enzyme-x://publication/{identifier}" in templates
    assert "enzyme-x://experiment/{experiment_id}" in templates
    assert "enzyme-x://dataset-version/{dataset_id}" in templates
    assert "enzyme-x://model-run/{run_id}" in templates
    assert "enzyme-x://artifact/{name}" in templates
    assert "enzyme-x://session/{session_id}" in templates

    prompts = {spec.name for spec in registry.prompts()}
    assert prompts == {
        "research_planning",
        "literature_review",
        "protein_assessment",
        "model_critique",
        "report_generation",
        "evidence_dossier",
        "experiment_plan_review",
        "workforce_synthesis_review",
    }
    for spec in registry.prompts():
        rendered = resolve_service(spec.template)(**{arg.name: "x" for arg in spec.arguments})
        assert rendered and "user" == rendered[0]["role"]
        assert GUARDRAILS in rendered[0]["content"]


def test_resources_declare_a_visible_field_projection() -> None:
    registry = build_registry()
    for spec in registry.resources():
        assert spec.visible_fields, f"{spec.uri_template} exposes no field projection"
        assert all(field.isidentifier() or field for field in spec.visible_fields)
        assert spec.mime_type


def test_trusted_writes_and_arbitrary_url_fetches_are_off_by_default() -> None:
    registry = build_registry()
    # Staged writes are the only writes enabled by default; trusted ones are not.
    writes = [spec for spec in registry.tools() if spec.is_write]
    assert writes and all(spec.harness_risk is ToolRisk.STAGED_WRITE for spec in writes)
    arbitrary = [spec for spec in registry.tools() if spec.egress is EgressProfile.ARBITRARY_URL]
    assert arbitrary == []
    # The web server exists but exposes nothing until the operator opts in.
    assert registry.tools("web") == []


def test_pinned_upstream_network_tools_are_visible_but_scoped_to_fixed_hosts() -> None:
    registry = build_registry()
    pinned = [spec for spec in registry.tools() if spec.network]
    assert pinned and all(spec.egress is EgressProfile.PINNED_UPSTREAM for spec in pinned)
    assert all(spec.pinned_hosts for spec in pinned)
    assert {spec.name for spec in pinned} <= set(registry.tool_names())

    enabled = build_registry(ServerOptions(network_enabled=True))
    arbitrary = [spec for spec in enabled.tools() if spec.egress is EgressProfile.ARBITRARY_URL]
    assert [spec.name for spec in arbitrary] == ["web.fetch_metadata"]
    assert arbitrary[0].permission is PermissionClass.NETWORK
    assert arbitrary[0].pinned_hosts == ()


def test_registry_refuses_duplicates_and_misplaced_servers() -> None:
    registry = McpRegistry()
    registry.register_server(ServerDescriptor(name="demo", title="Demo", description="d"))
    spec = McpToolSpec(
        name="demo.read",
        description="read",
        server="demo",
        input_model=LimitArgs,
        output_model=HpcJobsOutput,
        service="enzyme_x.mcp.services.hpc_jobs",
    )
    registry.register_tool(spec)
    with pytest.raises(McpConfigurationError):
        registry.register_tool(spec)
    # Namespacing is rejected at construction, before anything is registered.
    with pytest.raises(ValueError):
        McpToolSpec(
            name="other.read",
            description="read",
            server="demo",
            input_model=LimitArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.hpc_jobs",
        )
    # A tool for a server that was never registered is rejected by the registry.
    with pytest.raises(McpConfigurationError):
        registry.register_tool(
            McpToolSpec(
                name="ghost.read",
                description="read",
                server="ghost",
                input_model=LimitArgs,
                output_model=HpcJobsOutput,
                service="enzyme_x.mcp.services.hpc_jobs",
            )
        )
    with pytest.raises(McpConfigurationError):
        registry.register_resource(
            McpResourceSpec(
                uri_template="enzyme-x://solid",
                name="solid",
                description="static resources are not supported by this registry",
                server="demo",
                service="enzyme_x.mcp.services.resource_protein",
            )
        )
    with pytest.raises(McpConfigurationError):
        registry.register_prompt(
            McpPromptSpec(
                name="orphan",
                description="orphan",
                server="missing",
                template="enzyme_x.mcp.prompts.literature_review",
                arguments=(PromptArgument("query", "q"),),
            )
        )


def test_tool_names_are_namespaced_and_unique() -> None:
    registry = build_registry()
    names = registry.tool_names()
    assert len(names) == len(set(names))
    for name in names:
        server = name.split(".", 1)[0]
        assert server in EXPECTED_SERVERS


def test_manifest_of_one_server_is_self_contained() -> None:
    registry = build_registry()
    manifest = registry.manifest("protein")
    assert manifest["server"]["name"] == "protein"
    assert {tool["server"] for tool in manifest["tools"]} == {"protein"}
    assert manifest["resources"]
    assert manifest["prompts"]
    assert registry.manifest()["servers"]


def test_unknown_lookups_raise_tool_not_found() -> None:
    registry = build_registry()
    with pytest.raises(McpToolNotFound):
        registry.get_tool("nope.nope")
    with pytest.raises(McpToolNotFound):
        registry.get_resource("enzyme-x://nope/{id}")
    with pytest.raises(McpToolNotFound):
        registry.get_prompt("nope")
    with pytest.raises(McpToolNotFound):
        registry.server("nope")


def test_registration_rejects_unresolvable_service_paths_at_call_time() -> None:
    registry = McpRegistry()
    registry.register_server(ServerDescriptor(name="demo", title="Demo", description="d"))
    registry.register_tool(
        McpToolSpec(
            name="demo.broken",
            description="broken",
            server="demo",
            input_model=IdentifierArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.does_not_exist",
        )
    )
    problems = registry.verify_bindings()
    assert problems and "does_not_exist" in problems[0]


def test_doctor_reports_the_resolved_audit_path(settings) -> None:
    from enzyme_x.mcp.discovery import doctor

    assert settings.mcp_audit_path is None
    report = doctor(settings)
    check = next(item for item in report["checks"] if item["name"] == "audit")
    assert check["status"] == "ok", check
    assert "audit.jsonl" in check["detail"]
    assert str(settings.data_dir) in check["detail"]
