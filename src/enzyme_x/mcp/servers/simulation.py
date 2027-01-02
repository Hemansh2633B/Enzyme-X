"""Simulation tool specifications attached to the existing protein/HPC servers."""

from __future__ import annotations

from enzyme_x.core.enums import EvidenceType
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpToolSpec,
    PermissionClass,
    ProvenanceLevel,
    ResourceIntensity,
)
from enzyme_x.mcp.servers.outputs import OperationOutput
from enzyme_x.mcp.services_simulation import (
    ActiveSiteFeatureArgs,
    BioEmuArgs,
    GromacsExportArgs,
    OpenMMEquilibrationArgs,
    SimulationEmptyArgs,
)

SERVICE_MODULE = "enzyme_x.mcp.services_simulation"


def _spec(
    *,
    server: str,
    verb: str,
    description: str,
    input_model: type,
    service: str,
    permission: PermissionClass = PermissionClass.READ,
    risk: ToolRisk = ToolRisk.READ_ONLY,
    intensity: ResourceIntensity = ResourceIntensity.LIGHT,
    needs_db: bool = True,
    approval: bool = False,
    timeout: float = 30.0,
    requires: tuple[str, ...] = (),
) -> McpToolSpec:
    return McpToolSpec(
        name=f"{server}.{verb}",
        description=description,
        server=server,
        input_model=input_model,
        output_model=OperationOutput,
        service=f"{SERVICE_MODULE}.{service}",
        permission=permission,
        harness_risk=risk,
        intensity=intensity,
        timeout_seconds=timeout,
        data_classification=DataClassification.INTERNAL,
        provenance=ProvenanceLevel.CHECKSUM,
        approval_required=approval,
        evidence_class=EvidenceType.COMPUTATIONAL,
        allowed_roles=frozenset(AGENT_ROLES),
        needs_db=needs_db,
        limitations=(
            "computational prediction; not experimental evidence",
            "optional backend availability and scientific validity are host/run specific",
        ),
        requires=requires,
    )


def _compute_allowed(registry: McpRegistry) -> bool:
    return registry.options.include_compute_tools or registry.options.include_write_tools


def register_protein(registry: McpRegistry) -> None:
    registry.register_tool(
        _spec(
            server="protein",
            verb="check_simulation_backends",
            description="Inspect simulation backends, hardware and external executables.",
            input_model=SimulationEmptyArgs,
            service="check_simulation_backends",
            needs_db=False,
        )
    )
    if not _compute_allowed(registry):
        return
    registry.register_tool(
        _spec(
            server="protein",
            verb="run_bioemu_ensemble",
            description="Run a monomer BioEmu ensemble with explicit stability/flexibility masks.",
            input_model=BioEmuArgs,
            service="run_bioemu_ensemble",
            permission=PermissionClass.COMPUTE,
            risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            approval=True,
            timeout=900.0,
            requires=("bioemu",),
        )
    )
    registry.register_tool(
        _spec(
            server="protein",
            verb="run_openmm_equilibration",
            description="Prepare and run short OpenMM minimization/NVT/NPT equilibration.",
            input_model=OpenMMEquilibrationArgs,
            service="run_openmm_equilibration",
            permission=PermissionClass.COMPUTE,
            risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            approval=True,
            timeout=900.0,
            requires=("openmm",),
        )
    )
    registry.register_tool(
        _spec(
            server="protein",
            verb="extract_active_site_features",
            description="Extract versioned catalytic-site, RMSD/RMSF and pose features.",
            input_model=ActiveSiteFeatureArgs,
            service="extract_active_site_features",
            permission=PermissionClass.COMPUTE,
            risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout=300.0,
        )
    )


def register_hpc(registry: McpRegistry) -> None:
    if not _compute_allowed(registry):
        return
    registry.register_tool(
        _spec(
            server="hpc",
            verb="export_gromacs_job",
            description="Export a GROMACS MDP/run/manifest/DAG bundle for multi-node MPI.",
            input_model=GromacsExportArgs,
            service="export_gromacs_job",
            permission=PermissionClass.COMPUTE,
            risk=ToolRisk.STAGED_WRITE,
            intensity=ResourceIntensity.MODERATE,
            needs_db=False,
            timeout=300.0,
            requires=("optional external GROMACS (LGPL-2.1)",),
        )
    )


__all__ = ["register_hpc", "register_protein"]
