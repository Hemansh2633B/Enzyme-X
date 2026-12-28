"""Evidence / reproducibility MCP server: EGIR sessions and run bundles, read-only."""

from __future__ import annotations

from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpPromptSpec,
    McpResourceSpec,
    McpToolSpec,
    PromptArgument,
    ProvenanceLevel,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import RunBundleOutput, SessionSummaryOutput
from enzyme_x.mcp.services import RunArgs, SessionArgs

SERVER = ServerDescriptor(
    name="evidence",
    title="Enzyme-X evidence and reproducibility",
    description=(
        "The authoritative EGIR session summary and reproduction bundles for training "
        "runs. EGIR remains the scientific control plane; MCP only reads it."
    ),
    instructions=(
        "Read evidence.session_summary for the authoritative state of a session and "
        "evidence.run_bundle for the recorded configuration, dataset checksum and artifact "
        "references of a run. Never promote a claim over MCP."
    ),
    limitations=(
        "read-only: claim promotion and approvals are not available over MCP",
        "bundles reference artifacts by checksum; weights and sequences are not transferred",
    ),
)


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    registry.register_tool(
        McpToolSpec(
            name="evidence.session_summary",
            description="Authoritative EGIR session summary: status, iterations, indicators, gaps.",
            server="evidence",
            input_model=SessionArgs,
            output_model=SessionSummaryOutput,
            service="enzyme_x.mcp.services.session_summary",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("read-only copy of EGIR state",),
        )
    )
    registry.register_tool(
        McpToolSpec(
            name="evidence.run_bundle",
            description="Reproducibility bundle for a training run, with artifact references.",
            server="evidence",
            input_model=RunArgs,
            output_model=RunBundleOutput,
            service="enzyme_x.mcp.services.run_bundle",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("verifies recorded checksums only",),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://session/{session_id}",
            name="research-session",
            description="One EGIR research session, projected onto its visible fields.",
            server="evidence",
            service="enzyme_x.mcp.services.resource_session",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "session_id",
                "objective",
                "status",
                "current_iteration",
                "indicators",
            ),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://artifact/{name}",
            name="artifact",
            description="An artifact reference by file name; never the bytes or the path.",
            server="evidence",
            service="enzyme_x.mcp.services.resource_artifact",
            data_classification=DataClassification.SENSITIVE,
            visible_fields=("uri", "media_type", "checksum", "description"),
            limitations=("returns a reference only; artifact bytes stay on the deployment",),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="research_planning",
            description="Plan bounded research questions for an EGIR session.",
            server="evidence",
            template="enzyme_x.mcp.prompts.research_planning",
            arguments=(
                PromptArgument("goal", "Research objective."),
                PromptArgument("session_id", "EGIR session id, if any.", required=False),
            ),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="report_generation",
            description="Draft a research report from an EGIR session's records.",
            server="evidence",
            template="enzyme_x.mcp.prompts.report_generation",
            arguments=(
                PromptArgument("session_id", "EGIR session id."),
                PromptArgument("audience", "Target audience.", required=False),
            ),
        )
    )
