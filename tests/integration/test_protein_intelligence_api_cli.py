"""Integration tests: Phase 2 FastAPI routes + Typer CLI groups (offline)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app


@pytest.fixture()
def api_client(db, session_factory, settings, make_protein):
    make_protein()
    app = create_app(settings=settings, session_factory=session_factory)
    return TestClient(app)


CLI_ENV_KEYS = ("ENZYME_X_DATA_DIR", "ENZYME_X_DATABASE_URL", "ENZYME_X_ENVIRONMENT")


@pytest.fixture()
def cli_env(monkeypatch, settings, db, make_protein):
    make_protein()
    env = {
        "ENZYME_X_DATA_DIR": str(settings.data_dir),
        "ENZYME_X_DATABASE_URL": str(settings.database_url),
        "ENZYME_X_ENVIRONMENT": "test",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env


# -- API ---------------------------------------------------------------------------------
def test_api_sequence_analysis_and_features(api_client) -> None:
    resp = api_client.get("/api/v1/proteins/A0A0K8P6T7/sequence-analysis")
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_valid"] is True
    assert body["sequence_sha256"]

    resp = api_client.post("/api/v1/proteins/A0A0K8P6T7/analyze", json={})
    assert resp.status_code == 200
    assert len(resp.json()["features"]) == 43

    resp = api_client.get("/api/v1/proteins/A0A0K8P6T7/features")
    assert resp.status_code == 200
    assert len(resp.json()["features"]) == 43


def test_api_unknown_protein_404(api_client) -> None:
    assert api_client.get("/api/v1/proteins/NOPE/sequence-analysis").status_code == 404
    assert api_client.get("/api/v1/proteins/NOPE/intelligence").status_code == 404
    assert api_client.get("/api/v1/proteins/NOPE/structures").status_code == 404


def test_api_embedding_generation_is_nonblocking_and_resumable(api_client) -> None:
    resp = api_client.post(
        "/api/v1/embeddings/generate",
        json={"protein_ids": ["A0A0K8P6T7"], "model_name": "fixture-test"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["execution_id"]
    assert body["status"] == "queued"

    # TestClient runs background tasks before returning subsequent responses.
    executions = api_client.get("/api/v1/model-executions").json()["executions"]
    assert len(executions) == 1
    assert executions[0]["status"] == "completed"
    assert executions[0]["success_count"] == 1

    embeddings = api_client.get("/api/v1/proteins/A0A0K8P6T7/embeddings").json()["embeddings"]
    assert len(embeddings) == 1
    assert embeddings[0]["model_name"] == "fixture-test"
    assert embeddings[0]["dimension"] == 16

    # Re-submitting reuses the cache (no duplicate embedding row).
    api_client.post(
        "/api/v1/embeddings/generate",
        json={"protein_ids": ["A0A0K8P6T7"], "model_name": "fixture-test"},
    )
    embeddings = api_client.get("/api/v1/proteins/A0A0K8P6T7/embeddings").json()["embeddings"]
    assert len(embeddings) == 1


def test_api_models_and_intelligence(api_client) -> None:
    models = api_client.get("/api/v1/models").json()["models"]
    names = {m["model_name"] for m in models}
    assert "esm2" in names and "esm2-650m" in names and "fixture-test" in names

    api_client.post("/api/v1/proteins/A0A0K8P6T7/analyze", json={})
    profile_resp = api_client.get("/api/v1/proteins/A0A0K8P6T7/intelligence")
    assert profile_resp.status_code == 200
    profile = profile_resp.json()
    assert len(profile["categories"]["sequence_descriptor"]) == 43
    assert profile["categories"]["structural_descriptor"] == []


def test_api_embed_generate_requires_targets(api_client) -> None:
    resp = api_client.post("/api/v1/embeddings/generate", json={})
    assert resp.status_code == 422


# -- CLI -----------------------------------------------------------------------------------
def test_cli_proteins_validate_analyze_profile(cli_env) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["proteins", "validate", "A0A0K8P6T7"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "valid" in result.output.lower()

    result = runner.invoke(cli_app, ["proteins", "analyze", "A0A0K8P6T7"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "43 descriptors" in result.output

    result = runner.invoke(cli_app, ["proteins", "profile", "A0A0K8P6T7"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "sequence_descriptor" in result.output


def test_cli_features_extract(cli_env) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["features", "extract", "A0A0K8P6T7"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "molecular_weight" in result.output
    assert "theoretical_pi" in result.output


def test_cli_embeddings_models_info_generate_status(cli_env) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["embeddings", "models"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "esm2" in result.output
    assert "fixture-test" in result.output

    result = runner.invoke(cli_app, ["embeddings", "info"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "facebook/esm2_t33_650M_UR50D" in result.output

    result = runner.invoke(
        cli_app,
        ["embeddings", "generate", "A0A0K8P6T7", "--model-name", "fixture-test"],
        env=cli_env,
    )
    assert result.exit_code == 0, result.output
    assert "execution" in result.output
    assert "success=1" in result.output

    result = runner.invoke(
        cli_app, ["embeddings", "status", "--protein", "A0A0K8P6T7"], env=cli_env
    )
    assert result.exit_code == 0, result.output
    assert "fixture-test" in result.output


def test_cli_structures_status_and_intelligence_export(cli_env, tmp_path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli_app, ["structures", "status", "--protein", "A0A0K8P6T7"], env=cli_env
    )
    assert result.exit_code == 0, result.output

    csv_out = tmp_path / "features.csv"
    result = runner.invoke(
        cli_app,
        ["intelligence", "export", "A0A0K8P6T7", "--format", "csv", "--output", str(csv_out)],
        env=cli_env,
    )
    assert result.exit_code == 0, result.output
    text = csv_out.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    assert "feature_name" in header
    assert "sequence_sha256" in header
    assert "molecular_weight" in text

    json_out = tmp_path / "profile.json"
    result = runner.invoke(
        cli_app,
        ["intelligence", "report", "A0A0K8P6T7", "--output", str(json_out)],
        env=cli_env,
    )
    assert result.exit_code == 0, result.output
    assert json_out.exists()


def test_cli_doctor_check_protein_models(cli_env) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["doctor", "--check-protein-models"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "torch" in result.output
    assert "Protein model configured" in result.output
