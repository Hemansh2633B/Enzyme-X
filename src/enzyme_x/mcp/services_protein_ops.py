"""Canonical service bindings for the protein-operations MCP server.

Every function here is thin on purpose: it builds the canonical
:class:`ProteinIntelligenceService` (or the model gateway) from the call context and
delegates to :mod:`enzyme_x.protein_intelligence.operations`. The envelope that
comes back — result, checksummed artefacts, software versions, parameters,
warnings, limitations, source ids and claim class — is passed through intact, so an
agent can see *how* a value was produced.

Two rules hold throughout:

* a prediction is never returned as a measurement (the claim class travels with it);
* a refusal is explicit — an unconfigured tool or model becomes an ``unavailable``
  outcome naming what is missing, never an empty-but-successful answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.harness.tools import ArgsModel
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.mcp.services import project_resource
from enzyme_x.protein_intelligence.operations import (
    OperationArtifactStore,
    OperationOutcome,
    analyse_secondary_structure,
    analyse_solvent_accessibility,
    annotate_protein_families,
    annotate_protein_interpro,
    build_design_plan,
    build_protein_dossier,
    cluster_sequences,
    default_operation_store,
    describe_definitions,
    generate_three_di_tokens,
    search_sequence_homologues,
    search_structural_homologues,
    tool_catalogue_status,
    unavailable,
)
from enzyme_x.protein_intelligence.operations import outcome as operation_outcome
from enzyme_x.protein_intelligence.operations import service as ops
from enzyme_x.protein_intelligence.operations.semantics import SimilarityThresholds
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
)

# ---------------------------------------------------------------------------
# argument models
# ---------------------------------------------------------------------------


class ResolveArgs(ArgsModel):
    identifier: str = Field(
        min_length=1, max_length=120, description="UniProt accession, record id or protein name."
    )


class StructureListArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    limit: int = Field(default=10, ge=1, le=50)


class StructureFetchArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    source: str = Field(pattern="^(rcsb_pdb|alphafold_db)$")
    external_id: str = Field(min_length=1, max_length=40)
    model_version: str | None = Field(default=None, max_length=40)


class DescriptorArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    save: bool = Field(
        default=False, description="Persist the feature set when the deployment allows writes."
    )


class PredictionArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    nim_key: str = Field(default="nim-openfold3", max_length=60)
    output_format: str = Field(default="cif", pattern="^(cif|pdb)$")
    diffusion_samples: int = Field(default=1, ge=1, le=5)


class ToolScanArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)


class StructureToolArgs(ArgsModel):
    structure_id: str = Field(min_length=1, max_length=64)


class HomologueArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    limit: int = Field(default=25, ge=1, le=100)
    sensitivity: str = Field(default="configured", pattern="^(strict|configured|loose)$")


class ClusterArgs(ArgsModel):
    protein_ids: list[str] = Field(min_length=2, max_length=50)
    min_identity: float = Field(default=0.3, ge=0.0, le=1.0)
    coverage: float = Field(default=0.8, ge=0.0, le=1.0)
    sensitivity: str = Field(default="configured", pattern="^(strict|configured|loose)$")


class StructuralSearchArgs(ArgsModel):
    structure_id: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=25, ge=1, le=100)


class ThreeDiArgs(ArgsModel):
    structure_id: str = Field(min_length=1, max_length=64)


class DossierArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    include_tools: bool = Field(
        default=False,
        description="Run DSSP/FreeSASA/HMMER/InterProScan for this dossier (slow).",
    )
    include_homologues: bool = Field(default=True)
    structure_limit: int = Field(default=5, ge=1, le=20)


class DesignPlanArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    task_definition: str = Field(default="petase-variant-redesign-v1", max_length=80)
    mutations: list[str] = Field(
        default_factory=list, description="Explicit substitutions such as A45G."
    )
    rationale: str = Field(min_length=20, max_length=2000)


class AssayContextArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    limit: int = Field(default=100, ge=1, le=500)


class EmbeddingArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    model_key: str = Field(default="esm2", max_length=80)
    force: bool = Field(default=False, description="Recompute instead of reusing the cache.")


class StructuralFeatureArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    source: str = Field(pattern="^(rcsb_pdb|alphafold_db)$")
    external_id: str = Field(min_length=1, max_length=40)
    model_version: str | None = Field(default=None, max_length=40)
    run_dssp: bool = False
    run_freesasa: bool = False


class InteractionArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=120)
    scope: str = Field(
        default="soluble_substrate_binding",
        pattern=(
            "^(soluble_substrate_binding|polymer_surface_association|"
            "protein_protein_interaction|unspecified)$"
        ),
        description="What the hypothesis is about; decides the caveats that travel with it.",
    )
    partner_sequence: str | None = Field(default=None, min_length=1, max_length=4096)
    ligand_smiles: str | None = Field(default=None, max_length=2000)
    ligand_ccd: str | None = Field(default=None, max_length=10)
    predict_affinity: bool = False
    diffusion_samples: int = Field(default=1, ge=1, le=5)


class EmptyArgs(ArgsModel):
    pass


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _service(ctx: McpCallContext) -> Any:
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    return ProteinIntelligenceService(ctx.require_db(), settings=ctx.settings)


def _gateway(ctx: McpCallContext) -> Any:
    from enzyme_x.model_zoo.gateway import ModelGateway

    return ModelGateway(ctx.settings)


def unavailable_outcome(operation: str, message: str) -> OperationOutcome:
    """An explicit 'cannot do this here' answer, with the reason."""
    return unavailable(operation, message, hints=[message])


def _payload(outcome: OperationOutcome) -> dict[str, Any]:
    """Flatten an outcome into the MCP payload, without deployment filesystem paths."""
    payload = outcome.to_payload()
    body = payload.pop("result", {})
    payload["result"] = body
    payload["artifacts"] = [_public_artifact(item) for item in payload.get("artifacts") or []]
    return payload


def _public_artifact(item: dict[str, Any]) -> dict[str, Any]:
    """Keep the reference (name + checksum), drop the absolute path.

    An agent needs to cite and verify an artefact; it does not need to know where
    the deployment keeps its data directory.
    """
    uri = str(item.get("uri") or item.get("path") or "")
    name = Path(uri).name if uri else ""
    public = dict(item)
    if name:
        public["uri"] = f"enzyme-x://artifact/{name}"
        public["name"] = name
    public.pop("path", None)
    return public


def _thresholds(ctx: McpCallContext) -> SimilarityThresholds:
    return SimilarityThresholds.from_settings(ctx.settings)


def _store(ctx: McpCallContext) -> OperationArtifactStore:
    return default_operation_store(ctx.settings)


# ---------------------------------------------------------------------------
# resolve / sequence / structures
# ---------------------------------------------------------------------------


def protein_ops_resolve(args: ResolveArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Resolve an identifier to one stored protein record (exact match only)."""
    return _payload(ops.resolve_protein(_service(ctx), args.identifier))


def protein_ops_sequence(args: ResolveArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Validated sequence plus the curated annotation fields this deployment stores."""
    return _payload(ops.retrieve_sequence_and_annotation(_service(ctx), args.identifier))


def protein_ops_structures(args: StructureListArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Stored experimental and predicted structures with provenance and checksums."""
    return _payload(ops.list_structures(_service(ctx), args.identifier, limit=args.limit))


def protein_ops_structure_fetch(args: StructureFetchArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Download and checksum one already-registered structure."""
    return _payload(
        ops.fetch_structure(
            _service(ctx),
            args.identifier,
            source=args.source,
            external_id=args.external_id,
            model_version=args.model_version,
        )
    )


def protein_ops_descriptors(args: DescriptorArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Physicochemical descriptors from the existing feature extractor."""
    return _payload(ops.compute_descriptors(_service(ctx), args.identifier, save=args.save))


def protein_ops_embedding_coverage(args: ResolveArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Embedding coverage with model name, revision and sequence match."""
    return _payload(ops.embedding_coverage(_service(ctx), args.identifier))


def protein_ops_structure_prediction(args: PredictionArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Structure hypothesis through the model gateway (prediction, never a measurement)."""
    return _payload(
        ops.predict_structure_hypothesis(
            _service(ctx),
            _gateway(ctx),
            args.identifier,
            nim_key=args.nim_key,
            output_format=args.output_format,
            diffusion_samples=args.diffusion_samples,
        )
    )


def protein_ops_assay_context(args: AssayContextArgs, ctx: McpCallContext) -> dict[str, Any]:
    """PAZy-style substrate and assay context, with material categories kept separate."""
    return _payload(
        ops.experimental_assay_context(_service(ctx), args.identifier, limit=args.limit)
    )


def protein_ops_embedding_models(args: EmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Registered embedding models (ESM-2, ProtT5, SaProt, ESMC) and runtime readiness."""
    return _payload(ops.list_embedding_models(_service(ctx)))


def protein_ops_generate_embeddings(args: EmbeddingArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Generate or reuse one embedding, with model revision and artefact checksum."""
    return _payload(
        ops.generate_embeddings(
            _service(ctx), args.identifier, model_key=args.model_key, force=args.force
        )
    )


def protein_ops_structural_features(
    args: StructuralFeatureArgs, ctx: McpCallContext
) -> dict[str, Any]:
    """Versioned structural descriptors for one stored structure."""
    return _payload(
        ops.compute_structural_features(
            _service(ctx),
            args.identifier,
            source=args.source,
            external_id=args.external_id,
            model_version=args.model_version,
            run_dssp=args.run_dssp,
            run_freesasa=args.run_freesasa,
        )
    )


def protein_ops_interaction_hypothesis(
    args: InteractionArgs, ctx: McpCallContext
) -> dict[str, Any]:
    """Interaction/complex hypothesis through the model gateway, with scope caveats."""
    return _payload(
        ops.predict_interaction_hypothesis(
            _service(ctx),
            _gateway(ctx),
            args.identifier,
            scope=args.scope,
            partner_sequence=args.partner_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
            predict_affinity=args.predict_affinity,
            diffusion_samples=args.diffusion_samples,
        )
    )


# ---------------------------------------------------------------------------
# external tools
# ---------------------------------------------------------------------------


def protein_ops_tool_status(args: EmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Which external binaries and databases are present, with their versions."""
    report = tool_catalogue_status(settings=ctx.settings)
    tools = report.get("tools", {})
    missing = sorted(name for name, item in tools.items() if not item.get("available"))
    return _payload(
        operation_outcome(
            "tools.catalogue",
            result=report,
            parameters={"checked": sorted(tools)},
            warnings=([f"not installed: {', '.join(missing)}"] if missing else []),
            limitations=[
                "presence is not capability: a binary can still lack databases or fail at run time",
            ],
        )
    )


def _sequence_for(ctx: McpCallContext, identifier: str) -> str:
    protein = _service(ctx).proteins.resolve(identifier)
    if protein is None:
        raise NotFoundError("Protein", identifier)
    text = normalize_sequence_for_analysis(protein.sequence)
    if not text:
        raise NotFoundError("sequence", identifier)
    return text


def protein_ops_family_scan(args: ToolScanArgs, ctx: McpCallContext) -> dict[str, Any]:
    """HMMER/Pfam family and domain scan of the stored sequence."""
    return _payload(
        annotate_protein_families(_sequence_for(ctx, args.identifier), settings=ctx.settings)
    )


def protein_ops_interproscan(args: ToolScanArgs, ctx: McpCallContext) -> dict[str, Any]:
    """InterProScan annotation of the stored sequence."""
    return _payload(
        annotate_protein_interpro(_sequence_for(ctx, args.identifier), settings=ctx.settings)
    )


def _structure_row(service: Any, structure_id: str) -> Any:
    from sqlalchemy import select

    from enzyme_x.database.protein_models import ProteinStructure

    row = service.session.scalar(
        select(ProteinStructure).where(ProteinStructure.id == structure_id)
    )
    if row is None:
        raise NotFoundError("structure", structure_id)
    return row


def _structure_file(ctx: McpCallContext, structure_id: str) -> Path:
    resolved = ops.resolve_structure_file(_service(ctx), structure_id)
    if not resolved.ok:
        raise NotFoundError("structure coordinates", structure_id)
    return Path(str(resolved.result["path"]))


def protein_ops_secondary_structure(args: StructureToolArgs, ctx: McpCallContext) -> dict[str, Any]:
    """DSSP secondary-structure assignment for one stored structure."""
    return _payload(
        analyse_secondary_structure(_structure_file(ctx, args.structure_id), settings=ctx.settings)
    )


def protein_ops_sasa(args: StructureToolArgs, ctx: McpCallContext) -> dict[str, Any]:
    """FreeSASA solvent accessibility for one stored structure."""
    return _payload(
        analyse_solvent_accessibility(
            _structure_file(ctx, args.structure_id), settings=ctx.settings
        )
    )


def protein_ops_three_di(args: ThreeDiArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Foldseek 3Di token string for one stored structure."""
    path = _structure_file(ctx, args.structure_id)
    return _payload(generate_three_di_tokens(path, settings=ctx.settings, store=_store(ctx)))


def protein_ops_sequence_search(args: HomologueArgs, ctx: McpCallContext) -> dict[str, Any]:
    """MMseqs2 search of the stored sequence against other stored sequences."""
    service = _service(ctx)
    sequence = _sequence_for(ctx, args.identifier)
    protein = service.proteins.resolve(args.identifier)
    if protein is None:  # pragma: no cover - _sequence_for already raised
        raise NotFoundError("Protein", args.identifier)
    targets: dict[str, str] = {}
    for row in service.proteins_with_sequences(limit=500):
        if row.id == protein.id:
            continue
        other = normalize_sequence_for_analysis(row.sequence)
        if other:
            targets[row.uniprot_accession or row.name or row.id] = other
    thresholds = _thresholds(ctx).preset(args.sensitivity)
    out = search_sequence_homologues(
        sequence,
        targets=targets,
        settings=ctx.settings,
        thresholds=thresholds,
        store=_store(ctx),
        limit=args.limit,
    )
    payload = _payload(out)
    payload["result"]["query_protein_id"] = protein.id
    payload["result"]["target_count"] = len(targets)
    return payload


def protein_ops_cluster(args: ClusterArgs, ctx: McpCallContext) -> dict[str, Any]:
    """MMseqs2 clustering of stored sequences (no caller-supplied paths)."""
    service = _service(ctx)
    sequences: dict[str, str] = {}
    for identifier in args.protein_ids:
        protein = service.proteins.resolve(identifier)
        if protein is None:
            raise NotFoundError("Protein", identifier)
        text = normalize_sequence_for_analysis(protein.sequence)
        if text:
            sequences[f"{protein.uniprot_accession or protein.id}"] = text
    if len(sequences) < 2:
        raise NotFoundError("sequences", ", ".join(args.protein_ids))
    min_identity, coverage = _cluster_parameters(ctx, args)
    out = cluster_sequences(
        sequences,
        settings=ctx.settings,
        store=_store(ctx),
        min_seq_id=min_identity,
        coverage=coverage,
    )
    payload = _payload(out)
    payload["result"]["sequence_count"] = len(sequences)
    payload["parameters"]["requested_sensitivity"] = args.sensitivity
    return payload


def _cluster_parameters(ctx: McpCallContext, args: ClusterArgs) -> tuple[float, float]:
    """Clustering identity/coverage, moved by the *named* sensitivity preset."""
    bounds = _thresholds(ctx).preset(args.sensitivity)
    return (
        max(args.min_identity, bounds.identity_homology_min),
        max(args.coverage, bounds.coverage_min),
    )


def protein_ops_structural_search(
    args: StructuralSearchArgs, ctx: McpCallContext
) -> dict[str, Any]:
    """Foldseek search of one stored structure against other stored structures."""
    service = _service(ctx)
    query = ops.resolve_structure_file(service, args.structure_id)
    if not query.ok:
        raise NotFoundError("structure coordinates", args.structure_id)
    query_row = _structure_row(service, args.structure_id)
    paths: list[Path] = []
    for row in service.repo.structures_for(query_row.protein_id):
        if row.id == args.structure_id:
            continue
        resolved = ops.resolve_structure_file(service, row.id)
        if resolved.ok:
            paths.append(Path(str(resolved.result["path"])))
    if not paths:
        return _payload(
            unavailable_outcome(
                "structure.foldseek_search",
                "no other stored structure is available as a search target",
            )
        )
    store = _store(ctx)
    combined = b"".join(path.read_bytes() for path in paths)
    handle = store.write_bytes(combined, kind="structures", name="targets", extension="pdb")
    out = search_structural_homologues(
        query_path=Path(str(query.result["path"])),
        target_path=Path(handle.uri),
        settings=ctx.settings,
        store=store,
        limit=args.limit,
    )
    payload = _payload(out)
    payload["result"]["target_count"] = len(paths)
    return payload


# ---------------------------------------------------------------------------
# dossier and design
# ---------------------------------------------------------------------------


def protein_ops_dossier(args: DossierArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Explainable dossier: sections, claim classes, gaps, contradictions, citations."""
    service = _service(ctx)
    dossier = build_protein_dossier(
        args.identifier,
        service=service,
        settings=ctx.settings,
        include_tools=args.include_tools,
        include_homologues=args.include_homologues,
        structure_limit=args.structure_limit,
    )
    payload = dossier.to_payload()
    payload["artifacts"] = payload.get("artifacts") or []
    payload["limitations"] = [gap.message for gap in dossier.gaps if gap.blocks_claim]
    return payload


def protein_ops_design_definitions(args: EmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Approved design task definitions, their constraints and review steps."""
    return {
        "count": len(describe_definitions()),
        "items": describe_definitions(),
        "limitations": [
            "definitions limit design to variants of existing PET-degrading-enzyme targets",
            "no sequence is generated by listing definitions",
        ],
    }


def protein_ops_design_plan(args: DesignPlanArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Constrained design plan for review; generation needs an approved plan."""
    plan = build_design_plan(
        _service(ctx),
        args.identifier,
        task_definition=args.task_definition,
        mutations=args.mutations,
        rationale=args.rationale,
    )
    payload = plan.model_dump(mode="json")
    payload["claim_class"] = "generated_hypothesis"
    payload["source_ids"] = [plan.target.protein_id]
    return payload


# ---------------------------------------------------------------------------
# resources
# ---------------------------------------------------------------------------


def resource_protein_dossier(variables: dict[str, str], ctx: McpCallContext) -> dict[str, Any]:
    """Dossier projection for ``enzyme-x://protein/{identifier}/dossier``."""
    dossier = build_protein_dossier(
        variables["identifier"],
        service=_service(ctx),
        settings=ctx.settings,
        include_tools=False,
        include_homologues=True,
        structure_limit=5,
    )
    body = dossier.to_payload()
    body["uri"] = f"enzyme-x://protein/{variables['identifier']}/dossier"
    return project_resource("protein_dossier", body)


__all__ = [
    "AssayContextArgs",
    "ClusterArgs",
    "DescriptorArgs",
    "DesignPlanArgs",
    "DossierArgs",
    "EmbeddingArgs",
    "EmptyArgs",
    "HomologueArgs",
    "InteractionArgs",
    "PredictionArgs",
    "ResolveArgs",
    "StructuralFeatureArgs",
    "StructuralSearchArgs",
    "StructureFetchArgs",
    "StructureListArgs",
    "StructureToolArgs",
    "ThreeDiArgs",
    "ToolScanArgs",
    "protein_ops_assay_context",
    "protein_ops_cluster",
    "protein_ops_descriptors",
    "protein_ops_design_definitions",
    "protein_ops_design_plan",
    "protein_ops_dossier",
    "protein_ops_embedding_coverage",
    "protein_ops_embedding_models",
    "protein_ops_family_scan",
    "protein_ops_generate_embeddings",
    "protein_ops_interaction_hypothesis",
    "protein_ops_interproscan",
    "protein_ops_resolve",
    "protein_ops_sasa",
    "protein_ops_secondary_structure",
    "protein_ops_sequence",
    "protein_ops_sequence_search",
    "protein_ops_structural_features",
    "protein_ops_structure_fetch",
    "protein_ops_structure_prediction",
    "protein_ops_structural_search",
    "protein_ops_structures",
    "protein_ops_three_di",
    "protein_ops_tool_status",
    "resource_protein_dossier",
]
