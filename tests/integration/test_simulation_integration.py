"""Integration tests for simulation persistence, migration, CLI and REST."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import alembic.command
import alembic.config
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.sim import app as simulation_cli
from enzyme_x.database.simulation_models import SimulationFeatureSet, SimulationRun
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.mcp.services_simulation import ActiveSiteFeatureArgs, extract_active_site_features
from enzyme_x.simulation.backends.base import BackendRegistry
from enzyme_x.simulation.backends.mock import MockBackend
from enzyme_x.simulation.errors import ArtifactChecksumError
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult, sha256_file
from enzyme_x.simulation.service import SimulationService


def test_service_persists_computational_run_and_phase2_features(db, make_protein, settings) -> None:
    protein = make_protein()
    registry = BackendRegistry()
    registry.register(MockBackend())
    service = SimulationService(db, settings, registry=registry)
    row = service.run(SimulationConfig(engine="mock"), protein_identifier=protein.id)
    assert row.status == "completed"
    assert row.record_type == "computational_prediction"
    assert row.provenance["experimental_validation"] is False
    stored = db.get(SimulationRun, row.id)
    assert stored is not None
    feature_rows = list(
        db.scalars(
            select(SimulationFeatureSet).where(
                SimulationFeatureSet.protein_id == protein.id,
                SimulationFeatureSet.category == "simulation_mechanistic",
            )
        )
    )
    assert len(feature_rows) == 1
    assert feature_rows[0].run_id == row.id
    assert feature_rows[0].config_hash == row.config_hash
    assert row.config["run_id"] == row.id
    assert feature_rows[0].metadata_["record_type"] == "computational_prediction"
    assert "availability" in feature_rows[0].metadata_
    assert feature_rows[0].metadata_["features"]["mock_completed"] is True


def test_artifact_checksum_verification(tmp_path: Path, settings) -> None:
    artifact = tmp_path / "trajectory.txt"
    artifact.write_text("coordinates", encoding="utf-8")
    result = SimulationResult(engine="mock")
    result.add_artifact("trajectory", artifact)
    service = SimulationService(None, settings)
    service.verify_result_artifacts(result)
    artifact.write_text("changed", encoding="utf-8")
    with pytest.raises(ArtifactChecksumError):
        service.verify_result_artifacts(result)


def test_simulation_api_submit_poll_and_features(settings, session_factory) -> None:
    app = create_app(settings, session_factory=session_factory)
    client = TestClient(app)
    assert client.get("/api/v1/simulation/backends").status_code == 200
    response = client.post(
        "/api/v1/simulation/runs",
        json={"wait": True, "config": {"engine": "mock", "sequence": "ACDE"}},
    )
    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["record_type"] == "computational_prediction"
    run_id = payload["id"]
    assert client.get(f"/api/v1/simulation/runs/{run_id}").status_code == 200
    features = client.get(f"/api/v1/simulation/runs/{run_id}/features")
    assert features.status_code == 200
    assert features.json()["record_type"] == "computational_prediction"
    assert features.json()["masks"]["mock_completed"] is False


def test_simulation_cli_dry_run(settings, session_factory, tmp_path: Path, monkeypatch) -> None:
    # The session_factory fixture has already built the schema in this database.
    structure = tmp_path / "input.pdb"
    structure.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n", encoding="utf-8"
    )
    env = {
        "ENZYME_X_DATA_DIR": str(settings.data_dir),
        "ENZYME_X_DATABASE_URL": settings.resolved_database_url,
    }
    monkeypatch.setenv("ENZYME_X_DATA_DIR", env["ENZYME_X_DATA_DIR"])
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", env["ENZYME_X_DATABASE_URL"])
    result = CliRunner().invoke(
        simulation_cli,
        [
            "run-openmm",
            "--structure",
            str(structure),
            "--steps",
            "1",
            "--dry-run",
            "--json",
        ],
        env=env,
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "dry_run"
    assert payload["record_type"] == "computational_prediction"


def test_simulation_migration_upgrade_and_downgrade(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "migration.db"
    url = f"sqlite:///{db_path}"
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", url)
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    package_dir = Path(__file__).resolve().parents[2] / "src" / "enzyme_x"
    config = alembic.config.Config()
    config.set_main_option("script_location", str(package_dir / "database" / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    alembic.command.upgrade(config, "head")
    connection = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "simulation_runs" in tables
        assert "simulation_feature_sets" in tables
    finally:
        connection.close()
    alembic.command.downgrade(config, "8b41f2c9d7ae")
    connection = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "simulation_runs" not in tables
        assert "simulation_feature_sets" not in tables
    finally:
        connection.close()
    alembic.command.upgrade(config, "head")
    connection = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "simulation_runs" in tables
        assert "simulation_feature_sets" in tables
    finally:
        connection.close()


def test_simulation_api_gromacs_export_forwards_mpi_metadata(
    settings, session_factory, tmp_path: Path
) -> None:
    structure = tmp_path / "input.pdb"
    structure.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n", encoding="utf-8"
    )
    output = tmp_path / "export"
    app = create_app(settings, session_factory=session_factory)
    client = TestClient(app)
    response = client.post(
        "/api/v1/simulation/export-gromacs",
        json={
            "config": {
                "engine": "gromacs",
                "structure_path": str(structure),
                "output_dir": str(output),
                "ensemble": "NVT",
                "steps": 25,
                "metadata": {"nodes": 2, "ranks_per_node": 4, "threads_per_rank": 2},
            }
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    dag = json.loads(Path(payload["dag"]).read_text(encoding="utf-8"))
    assert dag["mpi"] == {
        "nodes": 2,
        "ranks_per_node": 4,
        "total_ranks": 8,
        "threads_per_rank": 2,
        "slurm_launcher": "srun when SLURM_JOB_ID is set; otherwise mpirun",
    }
    assert "npt" not in {node["id"] for node in dag["nodes"]}
    script = Path(payload["run_script"]).read_text(encoding="utf-8")
    assert "-c nvt.gro -p topol.top -o production.tpr" in script


def test_mcp_extracts_from_run_artifact_and_links_feature_version(
    db, make_protein, settings, tmp_path: Path
) -> None:
    protein = make_protein()
    trajectory = tmp_path / "run.pdb"
    trajectory.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )
    registry = BackendRegistry()
    registry.register(MockBackend())
    service = SimulationService(db, settings, registry=registry)
    row = service.submit(
        SimulationConfig(engine="mock", sequence=protein.sequence), protein_identifier=protein.id
    )
    checksum = sha256_file(trajectory)
    row.status = "completed"
    row.artifacts = [
        {
            "kind": "final_structure",
            "path": str(trajectory),
            "sha256": checksum,
            "bytes": trajectory.stat().st_size,
        }
    ]
    row.artifact_checksums = {"final_structure": checksum}
    db.commit()
    ctx = McpCallContext(settings=settings, db=db, server="protein")
    operation = extract_active_site_features(ActiveSiteFeatureArgs(run_id=row.id), ctx)
    assert operation["status"] == "completed"
    stored = db.scalar(select(SimulationFeatureSet).where(SimulationFeatureSet.run_id == row.id))
    assert stored is not None
    assert stored.protein_id == protein.id
    assert stored.config_hash == row.config_hash
    assert stored.artifact_checksum == sha256_file(stored.artifact_path or "")
    assert stored.metadata_["features"]["backbone.rmsd_angstrom"] == 0.0
