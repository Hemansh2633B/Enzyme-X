"""API tests for model-registry / HPC / dataset-audit endpoints (Phase 9)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app


def _client(session_factory) -> TestClient:
    return TestClient(create_app(session_factory=session_factory))


def test_model_registry_endpoint_lists_cards_with_probes(session_factory) -> None:
    client = _client(session_factory)
    response = client.get("/api/v1/models/registry")
    assert response.status_code == 200
    models = response.json()["models"]
    keys = {m["key"] for m in models}
    assert {"esm2-650m", "esmc-300m", "esm3-sm-open", "openfold3", "rfdiffusion"} <= keys
    esmc = next(m for m in models if m["key"] == "esmc-300m")
    assert esmc["status"] == "implemented-gated"
    assert esmc["verified_here"] is False
    assert "esm" in esmc["modules_available"]
    fixture = next(m for m in models if m["key"] == "fixture-test")
    assert fixture["ready"] is True


def test_hpc_hardware_endpoint_is_graceful_without_gpu(session_factory) -> None:
    client = _client(session_factory)
    response = client.get("/api/v1/hpc/hardware")
    assert response.status_code == 200
    body = response.json()
    assert body["cpu_count"] is not None and body["cpu_count"] >= 1
    assert isinstance(body["gpus"], list)
    assert "sbatch" in body["schedulers_available"]
    assert "mmseqs" in body["tools_available"]
    # Availability is boolean presence, never host paths.
    assert all(isinstance(v, bool) for v in body["tools_available"].values())


def test_hpc_plan_endpoint(session_factory) -> None:
    client = _client(session_factory)
    response = client.get("/api/v1/hpc/plan")
    assert response.status_code == 200
    workloads = response.json()["workloads"]
    assert workloads["sequence_embedding_generation"]["fallback"]
    assert workloads["tree_regression"]["preferred"] == "cpu_parallel"


def test_datasets_audit_endpoint_on_empty_db(session_factory) -> None:
    client = _client(session_factory)
    response = client.get("/api/v1/datasets/audit")
    assert response.status_code == 200
    body = response.json()
    assert body["evidence_class"] == "experimental"
    assert body["total_experiments"] == 0
    assert body["polymer_target_eligible"]["pet_mass_loss"] == 0
