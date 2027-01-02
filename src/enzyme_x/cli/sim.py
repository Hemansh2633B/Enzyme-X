"""Typer commands for the simulation layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from enzyme_x.config import get_settings, reset_settings_cache
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.database.session import create_engine_and_sessionmaker
from enzyme_x.protein_intelligence.sequence.validation import sequence_sha256
from enzyme_x.simulation.errors import SimulationValidationError
from enzyme_x.simulation.features import (
    FeatureExtractionConfig,
    extract_mechanistic_features,
    load_trajectory,
    write_phase2_features,
)
from enzyme_x.simulation.gromacs import export_gromacs_bundle
from enzyme_x.simulation.schemas import SimulationConfig, sha256_file
from enzyme_x.simulation.service import SimulationService, run_to_dict, simulation_catalog

app = typer.Typer(help="Protein simulation, docking and biophysics.", no_args_is_help=True)
console = Console()


def _settings():
    reset_settings_cache()
    return get_settings()


def _service() -> tuple[SimulationService, Any]:
    settings = _settings()
    _engine, factory = create_engine_and_sessionmaker(settings)
    return SimulationService(None, settings), factory


def _emit(payload: Any, as_json: bool = False) -> None:
    if as_json:
        console.print_json(json.dumps(payload, default=str))
    else:
        console.print(payload)


def _error(exc: Exception) -> None:
    if isinstance(exc, EnzymeXError):
        typer.echo(f"Error: {exc}", err=True)
        if exc.hint:
            typer.echo(f"Hint: {exc.hint}", err=True)
        raise typer.Exit(code=exc.exit_code)
    typer.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
    raise typer.Exit(code=1)


def _int_list(value: str | None) -> list[int]:
    if not value:
        return []
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise SimulationValidationError("residue indices must be comma-separated integers") from exc


def _float_list(value: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise SimulationValidationError(
            "docking coordinates must be comma-separated numbers"
        ) from exc
    if len(values) != 3:
        raise SimulationValidationError("docking coordinates require exactly three values")
    return values


def _run_and_emit(
    config: SimulationConfig,
    *,
    protein: str | None,
    structure_id: str | None,
    as_json: bool,
) -> None:
    service, factory = _service()
    try:
        with factory() as session:
            service.db = session
            row = service.run(
                config,
                protein_identifier=protein,
                structure_id=structure_id,
                persist=True,
            )
            payload = run_to_dict(row)  # type: ignore[arg-type]
        _emit(payload, as_json)
        if payload["status"] == "failed":
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _error(exc)


@app.command("doctor")
def sim_doctor(
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable diagnostics."),
    require: bool = typer.Option(
        False, "--require", help="Fail if any optional backend is absent."
    ),
) -> None:
    """Report hardware, Python packages, platforms and external executables."""

    _ = _settings()  # refresh environment-driven settings for this invocation
    try:
        catalog = simulation_catalog()
    except Exception as exc:
        _error(exc)
    if as_json:
        _emit(catalog, True)
    else:
        table = Table(title="Enzyme-X simulation doctor")
        table.add_column("Component")
        table.add_column("Status")
        table.add_column("Detail")
        table.add_row(
            "Hardware preference", catalog["hardware"]["platform"], str(catalog["hardware"])
        )
        for backend in catalog["backends"]:
            table.add_row(
                f"Backend {backend['name']}",
                "available" if backend["available"] else "missing on this host",
                backend.get("reason") or backend["extra"],
            )
        for name, item in catalog["executables"].items():
            table.add_row(
                name, "available" if item["available"] else "missing on this host", item["package"]
            )
        table.add_row(
            "OpenMM platforms",
            "available" if catalog["openmm_platforms"]["available"] else "missing on this host",
            ", ".join(catalog["openmm_platforms"].get("names", []))
            or catalog["openmm_platforms"].get("reason", ""),
        )
        console.print(table)
    if require:
        missing = [
            item["name"]
            for item in catalog["backends"]
            if item["name"] != "mock" and not item["available"]
        ]
        if missing:
            typer.echo(f"Missing optional backends: {', '.join(missing)}", err=True)
            raise typer.Exit(code=1)


@app.command("run-openmm")
def sim_run_openmm(
    structure: str = typer.Option(..., "--structure", "-s", help="PDB or mmCIF input."),
    protein: str | None = typer.Option(None, "--protein"),
    structure_id: str | None = typer.Option(None, "--structure-id"),
    force_field: str = typer.Option("amber14/protein.ff14SB", "--force-field"),
    solvent_model: str = typer.Option("TIP3P", "--solvent"),
    temperature_k: float = typer.Option(310.0, "--temperature-k"),
    steps: int = typer.Option(1000, "--steps", min=1),
    length_ns: float = typer.Option(0.0, "--length-ns", min=0),
    seed: int = typer.Option(42, "--seed", min=0),
    platform: str | None = typer.Option(None, "--platform"),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Prepare and run short OpenMM minimization/NVT/NPT equilibration."""

    config = SimulationConfig(
        engine="openmm",
        structure_path=structure,
        structure_id=structure_id,
        sequence=None,
        force_field=force_field,
        solvent_model=solvent_model,
        temperature_k=temperature_k,
        steps=steps,
        simulation_length_ns=length_ns,
        seed=seed,
        platform=platform,
        output_dir=output_dir,
        dry_run=dry_run,
    )
    _run_and_emit(config, protein=protein, structure_id=structure_id, as_json=as_json)


@app.command("run-bioemu")
def sim_run_bioemu(
    sequence: str | None = typer.Option(None, "--sequence"),
    protein: str | None = typer.Option(None, "--protein"),
    checkpoint: str = typer.Option("bioemu-v1.0", "--checkpoint"),
    num_samples: int = typer.Option(100, "--num-samples", min=1),
    seed: int = typer.Option(42, "--seed", min=0),
    relaxation: bool = typer.Option(
        False, "--relaxation", help="Request optional bioemu[md] relaxation."
    ),
    loop_residues: str | None = typer.Option(
        None, "--loop-residues", help="Comma-separated residue indices."
    ),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Sample a monomer BioEmu ensemble and extract stability/flexibility features."""

    config = SimulationConfig(
        engine="bioemu",
        sequence=sequence,
        checkpoint=checkpoint,
        num_samples=num_samples,
        seed=seed,
        relaxation=relaxation,
        loop_residues=_int_list(loop_residues),
        output_dir=output_dir,
        dry_run=dry_run,
    )
    _run_and_emit(config, protein=protein, structure_id=None, as_json=as_json)


@app.command("dock")
def sim_dock(
    structure: str = typer.Option(..., "--structure", "-s", help="Prepared receptor PDBQT."),
    ligand_path: str = typer.Option(..., "--ligand", "-l", help="Prepared ligand PDBQT."),
    center: str = typer.Option(..., "--center", help="Docking-box center: x,y,z."),
    size: str = typer.Option(..., "--size", help="Docking-box dimensions: x,y,z."),
    engine: str = typer.Option("vina", "--engine", help="vina (the included engine)."),
    executable: str | None = typer.Option(None, "--executable"),
    seed: int = typer.Option(42, "--seed", min=0),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Dock a prepared PET oligomer, MHET, or BHET ligand with Vina."""

    try:
        if engine.lower() != "vina":
            raise SimulationValidationError("only the Vina docking engine is included")
        config = SimulationConfig(
            engine="vina",
            structure_path=structure,
            ligand_path=ligand_path,
            docking_center=_float_list(center),
            docking_size=_float_list(size),
            executable=executable,
            seed=seed,
            output_dir=output_dir,
            dry_run=dry_run,
        )
    except Exception as exc:
        _error(exc)
    _run_and_emit(config, protein=None, structure_id=None, as_json=as_json)


@app.command("ensemble")
def sim_ensemble(
    input_path: str = typer.Option(
        ..., "--input", "-i", help="JSON feature-to-observations mapping."
    ),
    output_dir: str = typer.Option(..., "--output-dir", "-o"),
    protein: str | None = typer.Option(None, "--protein"),
    run_id: str | None = typer.Option(None, "--run-id"),
    engine: str = typer.Option("fixture", "--engine"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Summarize an explicit ensemble fixture without invoking a scientific engine."""

    try:
        payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
        observations = payload.get("observations", payload) if isinstance(payload, dict) else None
        if not isinstance(observations, dict):
            raise SimulationValidationError("ensemble input must be a JSON object")
        if protein or run_id:
            service, factory = _service()
            with factory() as session:
                service.db = session
                result = service.ensemble_fixture(
                    observations,
                    output_dir=output_dir,
                    protein_identifier=protein,
                    run_id=run_id,
                    engine=engine,
                )
        else:
            service = SimulationService(None, settings=_settings())
            result = service.ensemble_fixture(observations, output_dir=output_dir, engine=engine)
        _emit(result, as_json)
    except Exception as exc:
        _error(exc)


@app.command("export-gromacs")
def sim_export_gromacs(
    structure: str = typer.Option(..., "--structure", "-s"),
    output_dir: str = typer.Option(..., "--output-dir", "-o"),
    steps: int = typer.Option(
        0, "--steps", min=0, help="Explicit production steps; overrides length."
    ),
    length_ns: float = typer.Option(100.0, "--length-ns", min=0),
    temperature_k: float = typer.Option(310.0, "--temperature-k"),
    nodes: int = typer.Option(1, "--nodes", min=1),
    ranks_per_node: int = typer.Option(1, "--ranks-per-node", min=1),
    threads_per_rank: int = typer.Option(1, "--threads-per-rank", min=1),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Export MDP files, run scripts, manifest and MPI DAG without running GROMACS."""

    try:
        config = SimulationConfig(
            engine="gromacs",
            structure_path=structure,
            steps=steps,
            simulation_length_ns=length_ns,
            temperature_k=temperature_k,
            output_dir=output_dir,
            metadata={
                "nodes": nodes,
                "ranks_per_node": ranks_per_node,
                "threads_per_rank": threads_per_rank,
            },
        )
        payload = export_gromacs_bundle(
            config,
            output_dir=output_dir,
            nodes=nodes,
            ranks_per_node=ranks_per_node,
            threads_per_rank=threads_per_rank,
        )
        _emit(payload, as_json)
    except Exception as exc:
        _error(exc)


@app.command("features")
def sim_features(
    input_path: str = typer.Option(..., "--input", "-i", help="JSON/NPZ/PDB/mmCIF trajectory."),
    output_dir: str = typer.Option(..., "--output-dir", "-o"),
    protein: str | None = typer.Option(None, "--protein"),
    run_id: str | None = typer.Option(None, "--run-id", help="Link features to a simulation run."),
    engine: str = typer.Option("unknown", "--engine"),
    ser_og: str = typer.Option("SER:OG", "--ser-og"),
    his_ne2: str = typer.Option("HIS:NE2", "--his-ne2"),
    asp_od2: str = typer.Option("ASP:OD2", "--asp-od2"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Extract versioned mechanistic features and optionally write Phase 2 store rows."""

    try:
        frames, atom_names = load_trajectory(input_path)
        extraction = extract_mechanistic_features(
            frames,
            config=FeatureExtractionConfig(ser_og=ser_og, his_ne2=his_ne2, asp_od2=asp_od2),
            atom_names=atom_names,
            engine=engine,
        )
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        artifact = destination / "mechanistic_features.json"
        artifact.write_text(json.dumps(extraction, indent=2, sort_keys=True), encoding="utf-8")
        extraction["artifact"] = {"path": str(artifact), "sha256": sha256_file(artifact)}
        if protein or run_id:
            service, factory = _service()
            with factory() as session:
                service.db = session
                run_row = service.get(run_id) if run_id else None
                if run_row is not None and not run_row.protein_id:
                    raise SimulationValidationError(
                        "simulation run is not linked to a protein; supply --protein"
                    )
                if protein and run_row is not None and protein != run_row.protein_id:
                    # Identifiers may be accession/source ids, so resolve both below.
                    protein_row = service._protein(protein)
                    if protein_row is None or protein_row.id != run_row.protein_id:
                        raise SimulationValidationError(
                            "requested protein does not match the simulation run"
                        )
                if run_row is not None:
                    protein_identifier = protein or run_row.protein_id
                else:
                    protein_identifier = protein
                row = service._protein(protein_identifier)  # one identifier policy
                if row is None or not row.sequence:
                    raise SimulationValidationError(
                        "protein has no sequence for Phase 2 feature storage"
                    )
                if run_row is not None and row.id != run_row.protein_id:
                    raise SimulationValidationError(
                        "requested protein does not match the simulation run"
                    )
                digest = sequence_sha256(row.sequence)
                if digest is None:
                    raise SimulationValidationError(
                        "protein has no normalized sequence for Phase 2 feature storage"
                    )
                write_phase2_features(
                    session,
                    protein_id=row.id,
                    sequence_sha256=digest,
                    extraction=extraction,
                    artifact_path=str(artifact),
                    artifact_checksum=sha256_file(artifact),
                    engine=engine,
                    config_hash=run_row.config_hash if run_row else None,
                    run_id=run_row.id if run_row else None,
                )
        _emit(extraction, as_json)
    except Exception as exc:
        _error(exc)


__all__ = ["app"]
