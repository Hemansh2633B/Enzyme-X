"""Protein intelligence MCP server: stored protein records, read-only."""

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
from enzyme_x.mcp.servers.outputs import (
    ProteinExperimentsOutput,
    ProteinListOutput,
    ProteinProfileOutput,
)
from enzyme_x.mcp.services import IdentifierArgs, ProteinListArgs

SERVER = ServerDescriptor(
    name="protein",
    title="Enzyme-X protein intelligence",
    description=(
        "Protein records, their measured experiments and the annotations stored for "
        "them. No sequence analysis, embedding or structure prediction is run here."
    ),
    instructions=(
        "protein.profile summarises one record, protein.list finds candidates and "
        "protein.experiments returns measured assays. Annotations are not measurements: "
        "keep them apart in anything you write."
    ),
    limitations=(
        "no structure prediction or embedding is computed over MCP",
        "no Boltz/Chai/ESM or BioNeMo execution",
        "annotations are reported, not verified, by this server",
    ),
)


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    registry.register_tool(
        McpToolSpec(
            name="protein.profile",
            description="Stored record for one protein: identity, sequence length and counts.",
            server="protein",
            input_model=IdentifierArgs,
            output_model=ProteinProfileOutput,
            service="enzyme_x.mcp.services.protein_profile",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("reports stored annotations only",),
        )
    )
    registry.register_tool(
        McpToolSpec(
            name="protein.list",
            description="List stored proteins, optionally filtered by text or UniProt accession.",
            server="protein",
            input_model=ProteinListArgs,
            output_model=ProteinListOutput,
            service="enzyme_x.mcp.services.protein_list",
            data_classification=DataClassification.INTERNAL,
            allowed_roles=frozenset(AGENT_ROLES),
        )
    )
    registry.register_tool(
        McpToolSpec(
            name="protein.experiments",
            description="Measured experiments recorded for one protein (bounded to 50).",
            server="protein",
            input_model=IdentifierArgs,
            output_model=ProteinExperimentsOutput,
            service="enzyme_x.mcp.services.protein_experiments",
            data_classification=DataClassification.INTERNAL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("returns recorded assays only; nothing is re-measured",),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://protein/{identifier}",
            name="protein",
            description="One protein record, projected onto its visible fields.",
            server="protein",
            service="enzyme_x.mcp.services.resource_protein",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "id",
                "name",
                "uniprot_accession",
                "sequence_length",
                "verified",
                "source",
            ),
        )
    )
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://experiment/{experiment_id}",
            name="experiment",
            description="One recorded experiment, projected onto its visible fields.",
            server="protein",
            service="enzyme_x.mcp.services.resource_experiment",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "id",
                "protein_id",
                "publication_id",
                "endpoint",
                "metric_type",
                "value",
                "unit",
                "evidence_status",
            ),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="protein_assessment",
            description="Assess one protein record without inventing annotations.",
            server="protein",
            template="enzyme_x.mcp.prompts.protein_assessment",
            arguments=(PromptArgument("identifier", "Protein identifier or accession."),),
        )
    )
    # Optional simulation exposures share this server but remain compute-gated.
    from enzyme_x.mcp.servers.simulation import register_protein as _register_simulation

    _register_simulation(registry)
