"""Canonical service bindings for simulation MCP exposures."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import Field, model_validator

from enzyme_x.harness.tools import ArgsModel
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.protein_intelligence.sequence.validation import sequence_sha256
from enzyme_x.simulation.features import (
    FeatureExtractionConfig,
    extract_mechanistic_features,
    load_trajectory,
    write_phase2_features,
)
from enzyme_x.simulation.gromacs import export_gromacs_bundle
from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE, SimulationConfig, sha256_file
from enzyme_x.simulation.service import SimulationService, run_to_dict, simulation_catalog


class SimulationEmptyArgs(ArgsModel):
    pass


class SimulationProteinArgs(ArgsModel):
    protein: str | None = Field(default=None, min_length=1, max_length=200)
    sequence: str | None = Field(default=None, min_length=1, max_length=100_000)
    structure: str | None = Field(default=None, min_length=1, max_length=4096)
    structure_id: str | None = Field(default=None, min_length=1, max_length=100)
    ligand_smiles: str | None = Field(default=None, max_length=10_000)
    ligand_path: str | None = Field(default=None, max_length=4096)
    seed: int = Field(default=42, ge=0)
    output_dir: str | None = Field(default=None, max_length=4096)
    dry_run: bool = False
    approval_approver: str | None = Field(default=None, max_length=120)
    approval_reference: str | None = Field(default=None, max_length=200)


class BioEmuArgs(SimulationProteinArgs):
    checkpoint: str = Field(default="bioemu-v1.0", max_length=200)
    num_samples: int = Field(default=100, ge=1, le=100_000)
    relaxation: bool = False
    loop_residues: list[int] = Field(default_factory=list)


class OpenMMEquilibrationArgs(SimulationProteinArgs):
    temperature_k: float = Field(default=310.0, gt=0, le=1000)
    steps: int = Field(default=1000, ge=1)
    length_ns: float = Field(default=0.0, ge=0)
    force_field: str = Field(default="amber14/protein.ff14SB", max_length=500)
    solvent_model: str = Field(default="TIP3P", max_length=100)
    platform: str | None = Field(default=None, max_length=100)


class ActiveSiteFeatureArgs(ArgsModel):
    run_id: str | None = Field(default=None, min_length=1, max_length=100)
    trajectory: str | None = Field(default=None, min_length=1, max_length=4096)
    protein: str | None = Field(default=None, min_length=1, max_length=200)
    ser_og: str = "SER:OG"
    his_ne2: str = "HIS:NE2"
    asp_od2: str = "ASP:OD2"
    loop_residues: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_input(self) -> ActiveSiteFeatureArgs:
        if bool(self.run_id) == bool(self.trajectory):
            raise ValueError("provide exactly one of run_id or trajectory")
        return self


class GromacsExportArgs(ArgsModel):
    structure: str = Field(min_length=1, max_length=4096)
    output_dir: str | None = Field(default=None, max_length=4096)
    steps: int = Field(default=0, ge=0, description="Explicit production steps; overrides length.")
    length_ns: float = Field(default=100.0, ge=0)
    temperature_k: float = Field(default=310.0, gt=0, le=1000)
    nodes: int = Field(default=1, ge=1, le=10_000)
    ranks_per_node: int = Field(default=1, ge=1, le=10_000)
    threads_per_rank: int = Field(default=1, ge=1, le=1024)


def _operation(
    operation: str, status: str, result: dict[str, Any], **kwargs: Any
) -> dict[str, Any]:
    return {
        "operation": operation,
        "status": status,
        "claim_class": PROVENANCE_RECORD_TYPE,
        "result": result,
        "parameters": kwargs.get("parameters", {}),
        "software": kwargs.get("software", {}),
        "checksums": kwargs.get("checksums", {}),
        "limitations": kwargs.get(
            "limitations",
            ["computational prediction; not an experimental measurement"],
        ),
        "generated_at": datetime.now(UTC).isoformat(),
    }


def _service(ctx: McpCallContext) -> SimulationService:
    return SimulationService(ctx.require_db(), ctx.settings)


def check_simulation_backends(args: SimulationEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    _ = args
    return _operation(
        "protein.check_simulation_backends",
        "completed",
        simulation_catalog(),
        limitations=["availability is a host probe, not a successful GPU/ML run"],
    )


def _run_persistent(
    args: SimulationProteinArgs, ctx: McpCallContext, config: SimulationConfig
) -> dict[str, Any]:
    service = _service(ctx)
    row = service.run(
        config,
        protein_identifier=args.protein,
        structure_id=args.structure_id,
        persist=True,
    )
    payload = run_to_dict(row)  # type: ignore[arg-type]
    return _operation(
        f"{ctx.server}.simulation_run",
        payload["status"],
        payload,
        parameters={"engine": config.engine, "seed": config.seed, "dry_run": config.dry_run},
        software=payload["versions"],
        checksums=payload["artifact_checksums"],
        limitations=["computational prediction; optional backend availability is host-specific"],
    )


def run_bioemu_ensemble(args: BioEmuArgs, ctx: McpCallContext) -> dict[str, Any]:
    config = SimulationConfig(
        engine="bioemu",
        sequence=args.sequence,
        structure_path=args.structure,
        structure_id=args.structure_id,
        checkpoint=args.checkpoint,
        num_samples=args.num_samples,
        seed=args.seed,
        relaxation=args.relaxation,
        loop_residues=args.loop_residues,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        metadata={
            "approval_approver": args.approval_approver,
            "approval_reference": args.approval_reference,
        },
    )
    return _run_persistent(args, ctx, config)


def run_openmm_equilibration(args: OpenMMEquilibrationArgs, ctx: McpCallContext) -> dict[str, Any]:
    config = SimulationConfig(
        engine="openmm",
        sequence=args.sequence,
        structure_path=args.structure,
        structure_id=args.structure_id,
        ligand_smiles=args.ligand_smiles,
        ligand_path=args.ligand_path,
        temperature_k=args.temperature_k,
        steps=args.steps,
        simulation_length_ns=args.length_ns,
        force_field=args.force_field,
        solvent_model=args.solvent_model,
        platform=args.platform,
        seed=args.seed,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        metadata={
            "approval_approver": args.approval_approver,
            "approval_reference": args.approval_reference,
        },
    )
    return _run_persistent(args, ctx, config)


def extract_active_site_features(
    args: ActiveSiteFeatureArgs, ctx: McpCallContext
) -> dict[str, Any]:
    service = _service(ctx)
    run_row = None
    trajectory_path = args.trajectory
    topology_path = None
    if args.run_id:
        run_row = service.get(args.run_id)
        service.verify_run_artifacts(run_row)
        artifacts = run_row.artifacts or []
        trajectory_item = next(
            (
                item
                for item in artifacts
                if item.get("kind") in {"ensemble", "trajectory", "final_structure"}
            ),
            None,
        )
        if trajectory_item is None:
            raise ValueError("run has no coordinate trajectory; provide a trajectory explicitly")
        trajectory_path = str(trajectory_item["path"])
        topology_item = next((item for item in artifacts if item.get("kind") == "topology"), None)
        if topology_item is not None:
            topology_path = str(topology_item["path"])
    assert trajectory_path is not None
    frames, atom_names = load_trajectory(trajectory_path, topology=topology_path)
    stability = (run_row.features or {}).get("stability.delta_g") if run_row else None
    extraction = extract_mechanistic_features(
        frames,
        config=FeatureExtractionConfig(
            ser_og=args.ser_og,
            his_ne2=args.his_ne2,
            asp_od2=args.asp_od2,
            loop_residues=args.loop_residues,
        ),
        atom_names=atom_names,
        stability_delta_g=stability,
        engine="trajectory",
    )
    directory = ctx.settings.simulation_runs_dir / "features" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "features.json"
    artifact.write_text(json.dumps(extraction, indent=2, sort_keys=True), encoding="utf-8")
    checksum = sha256_file(artifact)
    extraction["artifact"] = {"path": str(artifact), "sha256": checksum}
    protein_identifier = args.protein or (run_row.protein_id if run_row else None)
    if protein_identifier:
        protein = service._protein(protein_identifier)
        if protein is None or not protein.sequence:
            raise ValueError("protein has no sequence for Phase 2 feature storage")
        if run_row and run_row.protein_id and protein.id != run_row.protein_id:
            raise ValueError("requested protein does not match the simulation run")
        digest = sequence_sha256(protein.sequence)
        if digest is None:
            raise ValueError("protein has no normalized sequence for Phase 2 feature storage")
        write_phase2_features(
            ctx.require_db(),
            protein_id=protein.id,
            sequence_sha256=digest,
            extraction=extraction,
            artifact_path=str(artifact),
            artifact_checksum=checksum,
            engine="trajectory",
            config_hash=run_row.config_hash if run_row else None,
            run_id=run_row.id if run_row else None,
        )
    return _operation(
        "protein.extract_active_site_features",
        "completed",
        extraction,
        parameters={"run_id": args.run_id, "trajectory": args.trajectory},
        checksums={artifact.name: checksum},
    )


def export_gromacs_job(args: GromacsExportArgs, ctx: McpCallContext) -> dict[str, Any]:
    output = args.output_dir or str(ctx.settings.simulation_dir / "gromacs" / uuid.uuid4().hex)
    config = SimulationConfig(
        engine="gromacs",
        structure_path=args.structure,
        steps=args.steps,
        simulation_length_ns=args.length_ns,
        temperature_k=args.temperature_k,
        output_dir=output,
    )
    bundle = export_gromacs_bundle(
        config,
        output_dir=output,
        nodes=args.nodes,
        ranks_per_node=args.ranks_per_node,
        threads_per_rank=args.threads_per_rank,
    )
    return _operation(
        "hpc.export_gromacs_job",
        "completed",
        bundle,
        checksums=bundle["checksums"],
        limitations=[
            "export only; GROMACS was not executed",
            "validated topology required for complexes",
        ],
    )


__all__ = [
    "ActiveSiteFeatureArgs",
    "BioEmuArgs",
    "GromacsExportArgs",
    "OpenMMEquilibrationArgs",
    "SimulationEmptyArgs",
    "SimulationProteinArgs",
    "check_simulation_backends",
    "extract_active_site_features",
    "export_gromacs_job",
    "run_bioemu_ensemble",
    "run_openmm_equilibration",
]
