"""Model / BioNeMo MCP server: registered models and training runs, read-only.

Inference is deliberately absent: running a model is compute, it needs GPU
resources, budgets and an approval trail, and none of that belongs in a
read-only smoke surface.
"""

from __future__ import annotations

from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpResourceSpec,
    McpToolSpec,
    ProvenanceLevel,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import ModelRunsOutput
from enzyme_x.mcp.services import TargetArgs

SERVER = ServerDescriptor(
    name="models",
    title="Enzyme-X models",
    description=(
        "Registered prediction models and training runs with their recorded metrics, "
        "dataset linkage and artifact checksums."
    ),
    instructions=(
        "Use models.runs to inspect lineage and metrics. Metrics are reported as "
        "recorded; this server does not re-evaluate a model or run inference."
    ),
    limitations=(
        "no inference and no BioNeMo/ESM/Boltz execution",
        "metrics are copies of recorded values",
    ),
)


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    registry.register_tool(
        McpToolSpec(
            name="models.runs",
            description="Training runs and registered models, with recorded metrics.",
            server="models",
            input_model=TargetArgs,
            output_model=ModelRunsOutput,
            service="enzyme_x.mcp.services.model_runs",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("does not re-evaluate models",),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://model-run/{run_id}",
            name="model-run",
            description="One training run or registered model, projected onto visible fields.",
            server="models",
            service="enzyme_x.mcp.services.resource_model_run",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "id",
                "run_key",
                "target_key",
                "model_key",
                "status",
                "seed",
                "artifact_checksum",
            ),
        )
    )
