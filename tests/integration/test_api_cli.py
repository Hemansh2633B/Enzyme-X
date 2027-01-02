"""Integration tests: FastAPI endpoints and Typer CLI (offline)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.services.ingestion import IngestionService
from enzyme_x.sources.pazy.client import parse_protein


@pytest.fixture()
def client(db, session_factory, pazy_page):
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(p) for p in pazy_page["results"]])
    db.commit()
    app = create_app(session_factory=session_factory)
    return TestClient(app)


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["database"] == "ok"


def test_proteins_endpoints(client) -> None:
    response = client.get("/api/v1/proteins")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] is None
    assert len(body["items"]) == 2

    filtered = client.get("/api/v1/proteins", params={"substrate": "PET"})
    assert len(filtered.json()["items"]) == 2

    detail = client.get("/api/v1/proteins/A0A0K8P6T7")
    assert detail.status_code == 200
    assert detail.json()["name"] == "IsPETase"
    assert detail.json()["has_sequence"] is True
    assert "sequence" in detail.json()

    missing = client.get("/api/v1/proteins/does-not-exist")
    assert missing.status_code == 404


def test_other_endpoints(client, db) -> None:
    assert client.get("/api/v1/substrates").json()
    assert client.get("/api/v1/organisms").status_code == 200
    assert client.get("/api/v1/publications").status_code == 200
    assert client.get("/api/v1/experiments").status_code == 200
    assert client.get("/api/v1/evidence").status_code == 200
    assert client.get("/api/v1/ingestion-runs").status_code == 200
    assert client.get("/api/v1/datasets").status_code == 200
    assert client.get("/api/v1/sources").status_code == 200


def test_evidence_review_endpoint(client, db) -> None:
    import json
    from pathlib import Path

    from enzyme_x.research.evidence import claims_from_protein
    from enzyme_x.sources.pazy.client import parse_protein as pp

    fixture = json.loads(
        (Path(__file__).parent.parent / "fixtures" / "pazy_proteins_page.json").read_text()
    )
    service = IngestionService(db)
    service.ingest_evidence_claims(claims_from_protein(pp(fixture["results"][0])), commit=True)
    claims = client.get("/api/v1/evidence").json()["items"]
    assert claims
    claim_id = claims[0]["claim_id"]
    reviewed = client.post(
        f"/api/v1/evidence/{claim_id}/review", json={"status": "accepted", "note": "checked"}
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["review_status"] == "accepted"


def test_pagination_validation(client) -> None:
    response = client.get("/api/v1/proteins", params={"limit": 99999})
    assert response.status_code == 422


def test_cli_help_and_version() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0
    assert "Enzyme-X" in result.output
    result = runner.invoke(cli_app, ["version", "--version"])
    assert result.exit_code == 0


def test_cli_init_doctor_status_export_and_evidence(tmp_path, monkeypatch) -> None:
    from typer.testing import CliRunner

    db_url = f"sqlite:///{tmp_path / 'cli.db'}"
    env = {
        "ENZYME_X_DATA_DIR": str(tmp_path / "data"),
        "ENZYME_X_DATABASE_URL": db_url,
        "ENZYME_X_ENVIRONMENT": "test",
    }
    monkeypatch.setenv("ENZYME_X_DATA_DIR", env["ENZYME_X_DATA_DIR"])
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", db_url)
    monkeypatch.setenv("ENZYME_X_ENVIRONMENT", "test")

    runner = CliRunner()
    result = runner.invoke(cli_app, ["init"], env=env)
    assert result.exit_code == 0, result.output

    result = runner.invoke(cli_app, ["doctor"], env=env)
    assert result.exit_code == 0, result.output

    result = runner.invoke(cli_app, ["doctor", "--json"], env=env)
    assert result.exit_code == 0, result.output
    import json

    report = json.loads(result.output)
    assert report["ok"] is True
    assert any(check["name"] == "Python >= 3.11" for check in report["checks"])

    result = runner.invoke(cli_app, ["database", "status"], env=env)
    assert result.exit_code == 0, result.output
    assert "proteins" in result.output

    result = runner.invoke(cli_app, ["proteins", "list"], env=env)
    assert result.exit_code == 0, result.output

    result = runner.invoke(cli_app, ["evidence", "list"], env=env)
    assert result.exit_code == 0

    output = tmp_path / "export.csv"
    result = runner.invoke(
        cli_app,
        ["datasets", "export", "--format", "csv", "--table", "proteins", "--output", str(output)],
        env=env,
    )
    assert result.exit_code == 0, result.output
    assert output.exists()

    result = runner.invoke(cli_app, ["sources", "list"], env=env)
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli_app, ["evidence", "review", "claim_missing", "--status", "accepted"], env=env
    )
    assert result.exit_code == 1
