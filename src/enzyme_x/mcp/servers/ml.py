"""Scientific ML MCP server: dataset versions and their provenance, read-only."""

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
from enzyme_x.mcp.servers.outputs import DatasetVersionsOutput
from enzyme_x.mcp.services import TargetArgs

SERVER = ServerDescriptor(
    name="ml",
    title="Enzyme-X scientific ML",
    description=(
        "Versioned prediction datasets and imported datasets: what was trained on which "
        "records, with checksums."
    ),
    instructions=(
        "Check dataset version and checksum before trusting any metric. A dataset version "
        "is identified by (target, version) plus its artifact checksum."
    ),
    limitations=(
        "no training, fitting or feature computation over MCP",
        "observation-level rows are not exposed through this server",
    ),
)


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    registry.register_tool(
        McpToolSpec(
            name="ml.dataset_versions",
            description="List versioned prediction datasets and imported datasets.",
            server="ml",
            input_model=TargetArgs,
            output_model=DatasetVersionsOutput,
            service="enzyme_x.mcp.services.dataset_versions",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("identifiers and checksums only; no observation rows",),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://dataset-version/{dataset_id}",
            name="dataset-version",
            description="One prediction dataset version, projected onto visible fields.",
            server="ml",
            service="enzyme_x.mcp.services.resource_dataset_version",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "id",
                "target_key",
                "version",
                "status",
                "observation_count",
                "created_at",
            ),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="model_critique",
            description="Critique a training run or registered model against its own evidence.",
            server="ml",
            template="enzyme_x.mcp.prompts.model_critique",
            arguments=(PromptArgument("run_id", "Training run id, run key or model key."),),
        )
    )
