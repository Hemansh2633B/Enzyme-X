"""HPC/job MCP server: job records, read-only. Never submits or cancels work."""

from __future__ import annotations

from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpToolSpec,
    ProvenanceLevel,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import HpcJobOutput, HpcJobsOutput
from enzyme_x.mcp.services import JobArgs, LimitArgs

SERVER = ServerDescriptor(
    name="hpc",
    title="Enzyme-X HPC jobs",
    description=(
        "Local job records written when Enzyme-X submitted work to a scheduler. Status is "
        "the recorded status, not a live scheduler query."
    ),
    instructions=(
        "Treat job status as recorded state. Submission and cancellation are not available "
        "over MCP: they need an authenticated operator and the EGIR policy engine."
    ),
    limitations=(
        "no submission, cancellation or scheduling over MCP",
        "scheduler state is not re-queried; records may lag the cluster",
    ),
)


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    registry.register_tool(
        McpToolSpec(
            name="hpc.jobs",
            description="Recent HPC job records with status and timing.",
            server="hpc",
            input_model=LimitArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.hpc_jobs",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("local records only",),
        )
    )
    registry.register_tool(
        McpToolSpec(
            name="hpc.job_status",
            description="One HPC job record by id.",
            server="hpc",
            input_model=JobArgs,
            output_model=HpcJobOutput,
            service="enzyme_x.mcp.services.hpc_job_status",
            data_classification=DataClassification.INTERNAL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("local record only; not a scheduler query",),
        )
    )
