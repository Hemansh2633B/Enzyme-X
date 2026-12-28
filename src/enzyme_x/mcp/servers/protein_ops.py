"""Protein-operations MCP server: narrow, composable protein tools.

One tool per question an agent can actually answer — resolve, sequence+annotation,
structure listing, descriptors, embeddings, family/domain scan, secondary structure,
solvent accessibility, homologue search, clustering, structural search, 3Di tokens,
structure hypothesis, and the dossier. There is deliberately **no**
``analyze_everything``: the dossier is the composed view, and it says which evidence
is missing rather than filling gaps.

Exposure is tiered:

``read`` (default tier)
    Database and stored-artifact reads plus descriptor computation from a stored
    sequence. Nothing leaves the process.
``compute`` (needs ``mcp_enable_compute_tools`` or write tools)
    External binaries (HMMER, InterProScan, DSSP, FreeSASA, MMseqs2, Foldseek) and
    the model gateway. These are expensive and can only produce derived or
    predicted values, never measurements.

Every tool returns the operation envelope: structured result, checksummed
artifacts, software versions, the parameters and thresholds used, warnings and the
claim class. Predicted structures and designed variants are labelled predictions
and hypotheses; nothing here can record an experiment.
"""

from __future__ import annotations

from collections.abc import Callable

from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    EgressProfile,
    McpResourceSpec,
    McpToolSpec,
    PermissionClass,
    ProvenanceLevel,
    ResourceIntensity,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import (
    DesignDefinitionsOutput,
    DesignPlanOutput,
    DossierOutput,
    OperationOutput,
    ToolStatusOutput,
)
from enzyme_x.mcp.services_protein_ops import (
    AssayContextArgs,
    ClusterArgs,
    DescriptorArgs,
    DesignPlanArgs,
    DossierArgs,
    EmbeddingArgs,
    EmptyArgs,
    HomologueArgs,
    InteractionArgs,
    PredictionArgs,
    ResolveArgs,
    StructuralFeatureArgs,
    StructuralSearchArgs,
    StructureFetchArgs,
    StructureListArgs,
    StructureToolArgs,
    ThreeDiArgs,
    ToolScanArgs,
)

SERVER = ServerDescriptor(
    name="protein_ops",
    title="Enzyme-X protein operations",
    description=(
        "Resolve proteins, retrieve sequence and annotation, fetch structures, compute "
        "descriptors and embeddings coverage, run family/structure/homologue tools, and "
        "assemble an explainable protein dossier."
    ),
    instructions=(
        "Start with protein_ops.resolve and protein_ops.dossier. Every answer carries a "
        "claim_class: experimental_measurement, database_annotation, sequence_derived, "
        "structure_derived, model_prediction or generated_hypothesis. Never restate a "
        "prediction as a measurement, and treat a homologue or family match as a hypothesis "
        "about function, not proof of PET degradation. Report gaps the dossier names "
        "instead of guessing a value."
    ),
    limitations=(
        "similarity, homology, family membership and predicted structure never establish "
        "enzymatic activity",
        "binding of a soluble oligomer analogue is not breakdown of solid PET polymer",
        "external tools must be installed on the deployment; absence is reported, not hidden",
        "design is limited to variants of targets with experimental polymer-material evidence "
        "and requires an approved task definition plus human review",
    ),
)

_MEDIUM = 60.0
_LONG = 300.0


def _read_tools() -> tuple[Callable[[], McpToolSpec], ...]:
    return (
        lambda: McpToolSpec(
            name="protein_ops.resolve",
            description=(
                "Resolve a UniProt accession, record id or name to one stored protein, with "
                "the match basis and near-matches a reviewer should see."
            ),
            server="protein_ops",
            input_model=ResolveArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_resolve",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("exact match against stored records only",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.sequence",
            description=(
                "Validated sequence plus the curated annotation fields stored for the protein, "
                "with the annotation source named."
            ),
            server="protein_ops",
            input_model=ResolveArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_sequence",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=(
                "annotations are reproduced from the imported record, not re-verified",
                "no network retrieval: what is not stored is reported as missing",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.structures",
            description=(
                "Stored experimental and predicted structures with classification, checksum "
                "and model confidence."
            ),
            server="protein_ops",
            input_model=StructureListArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_structures",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("a predicted structure is not an experimentally resolved structure",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.descriptors",
            description="Physicochemical descriptors computed from the stored sequence.",
            server="protein_ops",
            input_model=DescriptorArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_descriptors",
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("descriptors are computed from sequence; they are not assays",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.embedding_coverage",
            description=(
                "Which registered models have an embedding for this protein, at which revision, "
                "and whether it matches the current sequence."
            ),
            server="protein_ops",
            input_model=ResolveArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_embedding_coverage",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("embeddings from different revisions are not comparable",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.tool_status",
            description="Which external binaries and databases are installed, with versions.",
            server="protein_ops",
            input_model=EmptyArgs,
            output_model=ToolStatusOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_tool_status",
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.PUBLIC,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("reports presence and version only; nothing is executed",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.assay_context",
            description=(
                "Stored PAZy-style substrate and assay context: substrate material, material "
                "category, conditions, method, products and evidence status per measurement."
            ),
            server="protein_ops",
            input_model=AssayContextArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_assay_context",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=(
                "reproduces stored measurements; nothing is re-measured",
                "oligomer-only observations are never summarised as polymer degradation",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.embedding_models",
            description=(
                "Registered embedding models (ESM-2 variants, ProtT5, SaProt, ESMC) with "
                "their backend and runtime readiness."
            ),
            server="protein_ops",
            input_model=EmptyArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_embedding_models",
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.PUBLIC,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("listing a model does not download its weights",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.dossier",
            description=(
                "Explainable protein dossier: identity, sequence consistency, experimental "
                "evidence by material category, families, homologues, structures, annotated "
                "sites, descriptors, embeddings, evidence gaps, contradictions and citations."
            ),
            server="protein_ops",
            input_model=DossierArgs,
            output_model=DossierOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_dossier",
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=(
                "gaps are reported, never filled with an inferred value",
                "oligomer and polymer evidence stay separated per measurement",
            ),
        ),
    )


def _compute_tools() -> tuple[Callable[[], McpToolSpec], ...]:
    return (
        lambda: McpToolSpec(
            name="protein_ops.structure_fetch",
            description="Download and checksum one already-registered RCSB or AlphaFold structure.",
            server="protein_ops",
            input_model=StructureFetchArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_structure_fetch",
            permission=PermissionClass.NETWORK,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            data_classification=DataClassification.PUBLIC,
            provenance=ProvenanceLevel.CHECKSUM,
            network=True,
            egress=EgressProfile.PINNED_UPSTREAM,
            pinned_hosts=("files.rcsb.org", "alphafold.ebi.ac.uk"),
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=(
                "only fetches entries already registered for this deployment",
                "the URL is built from the record, never from the caller",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.generate_embeddings",
            description=(
                "Generate (or reuse) one embedding for a stored protein, with the model "
                "revision, layer, pooling and artefact checksum."
            ),
            server="protein_ops",
            input_model=EmbeddingArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_generate_embeddings",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("torch", "transformers"),
            limitations=(
                "an embedding is a model representation, not a functional annotation",
                "revisions are not comparable; the revision travels with the artefact",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.structural_features",
            description=(
                "Versioned structural descriptors for one stored structure, optionally with "
                "DSSP and FreeSASA layers."
            ),
            server="protein_ops",
            input_model=StructuralFeatureArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_structural_features",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("dssp", "freesasa"),
            limitations=(
                "predicted structures yield model descriptors, not observed conformers",
                "DSSP/FreeSASA layers need their binaries; absence is reported",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.interaction_hypothesis",
            description=(
                "Complex/interaction hypothesis through the model gateway (Boltz-2) for a "
                "declared scope, with predicted affinities labelled as predictions."
            ),
            server="protein_ops",
            input_model=InteractionArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_interaction_hypothesis",
            permission=PermissionClass.NETWORK,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            network=True,
            egress=EgressProfile.PINNED_UPSTREAM,
            pinned_hosts=("integrate.api.nvidia.com",),
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("nim-boltz2", "NIM_*_URL", "NIM_API_KEY"),
            limitations=(
                "binding a soluble oligomer analogue does not establish solid-PET breakdown",
                "soluble-substrate binding, polymer degradation and protein-protein "
                "interaction stay separate",
                "predicted affinities are never measured affinities",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.family_scan",
            description="HMMER/Pfam family and domain scan of the stored sequence.",
            server="protein_ops",
            input_model=ToolScanArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_family_scan",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("hmmscan", "pfam_hmm_path"),
            limitations=("family membership is annotation, not evidence of activity",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.interproscan",
            description="InterProScan annotation of the stored sequence.",
            server="protein_ops",
            input_model=ToolScanArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_interproscan",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("interproscan",),
            limitations=("runs the local InterProScan installation and its databases",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.secondary_structure",
            description="DSSP secondary-structure assignment for one stored structure.",
            server="protein_ops",
            input_model=StructureToolArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_secondary_structure",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("dssp",),
            limitations=("assignment reflects the stored coordinates, predicted or not",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.sasa",
            description="FreeSASA solvent accessibility for one stored structure.",
            server="protein_ops",
            input_model=StructureToolArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_sasa",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("freesasa",),
            limitations=("SASA of a predicted model is not a measured surface",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.three_di",
            description="Foldseek 3Di token string for one stored structure.",
            server="protein_ops",
            input_model=ThreeDiArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_three_di",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("foldseek",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.sequence_search",
            description=(
                "MMseqs2 search of the stored sequence against other stored sequences, with "
                "identity/coverage thresholds and their sensitivity reported."
            ),
            server="protein_ops",
            input_model=HomologueArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_sequence_search",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("mmseqs",),
            limitations=(
                "searches only sequences already in this deployment",
                "a hit is a similarity result, not proof of shared function",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.cluster",
            description="MMseqs2 clustering of stored sequences (caller passes protein ids only).",
            server="protein_ops",
            input_model=ClusterArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_cluster",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("mmseqs",),
            limitations=("cluster membership is a similarity statement, not a function",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.structural_search",
            description="Foldseek search of one stored structure against other stored structures.",
            server="protein_ops",
            input_model=StructuralSearchArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_structural_search",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("foldseek",),
            limitations=(
                "structural similarity does not transfer catalytic activity",
                "match probability is reported, never re-tuned",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.structure_prediction",
            description=(
                "Structure hypothesis through the model gateway, with the model's confidence "
                "and deployment identity."
            ),
            server="protein_ops",
            input_model=PredictionArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_structure_prediction",
            permission=PermissionClass.NETWORK,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            network=True,
            egress=EgressProfile.PINNED_UPSTREAM,
            pinned_hosts=("integrate.api.nvidia.com",),
            allowed_roles=frozenset(AGENT_ROLES),
            requires=("nim-*", "NIM_*_URL", "NIM_API_KEY"),
            limitations=(
                "a predicted structure is never an experimentally resolved structure",
                "requires a configured, licensed model deployment",
                "the gateway endpoint comes from operator configuration, not from the caller",
            ),
        ),
        lambda: McpToolSpec(
            name="protein_ops.design_definitions",
            description="Approved design task definitions, their constraints and review steps.",
            server="protein_ops",
            input_model=EmptyArgs,
            output_model=DesignDefinitionsOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_design_definitions",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.GOVERNANCE_GATED,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.PUBLIC,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("listing definitions generates nothing",),
        ),
        lambda: McpToolSpec(
            name="protein_ops.design_plan",
            description=(
                "Constrained design plan for review: target evidence, explicit mutations, "
                "limits and the review steps still required."
            ),
            server="protein_ops",
            input_model=DesignPlanArgs,
            output_model=DesignPlanOutput,
            service="enzyme_x.mcp.services_protein_ops.protein_ops_design_plan",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.GOVERNANCE_GATED,
            intensity=ResourceIntensity.LIGHT,
            timeout_seconds=_MEDIUM,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            approval_required=True,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=(
                "plans are not executed: generation needs an approved definition and a named "
                "human reviewer",
                "every planned variant remains a hypothesis until expressed and assayed",
            ),
        ),
    )


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    for build in _read_tools():
        registry.register_tool(build())
    compute_allowed = registry.options.include_compute_tools or registry.options.include_write_tools
    if compute_allowed:
        for build in _compute_tools():
            registry.register_tool(build())
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://protein/{identifier}/dossier",
            name="protein-dossier",
            description=(
                "Evidence-grounded dossier for one protein: claim-classed sections, evidence "
                "gaps, contradictions and citations."
            ),
            server="protein_ops",
            service="enzyme_x.mcp.services_protein_ops.resource_protein_dossier",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_LONG,
            allowed_roles=frozenset(AGENT_ROLES),
            visible_fields=(
                "uri",
                "dossier_version",
                "identifier",
                "protein_id",
                "uniprot_accession",
                "status",
                "sections",
                "gaps",
                "contradictions",
                "citations",
                "thresholds",
                "classification_labels",
                "statement",
            ),
            limitations=("no live tool execution: gaps name what would be needed",),
        )
    )


__all__ = ["SERVER", "register"]
