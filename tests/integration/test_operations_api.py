"""The operations board over HTTP: one payload, honest empty states, real run data."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app
from enzyme_x.config import reset_settings_cache


def _client(tmp_path: Path, monkeypatch) -> TestClient:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    return TestClient(create_app())


def test_summary_is_one_payload_with_a_readiness_checklist(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    try:
        response = client.get("/api/v1/operations/summary")
        assert response.status_code == 200, response.text
        payload = response.json()

        assert set(payload) == {"product", "readiness", "evaluation", "policy", "data"}
        assert payload["product"]["package_version"]
        areas = {row["area"] for row in payload["readiness"]}
        assert areas == {"Database", "Evaluation", "Reference review", "Policy"}
        for row in payload["readiness"]:
            assert row["status"] in {"ready", "partial", "missing", "attention", "blocked"}
            assert isinstance(row["evidence"], dict)

        # Nothing has been run yet: the board says so and names the command.
        evaluation = payload["evaluation"]
        assert evaluation["latest_run"] is None
        assert evaluation["suite"]["n_tasks"] == 21
        assert evaluation["regression"]["status"] == "not_enough_runs"
        assert evaluation["regression"]["disclosed"]
    finally:
        reset_settings_cache()


def test_summary_reflects_a_stored_run(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    try:
        created = client.post(
            "/api/v1/evaluation/runs",
            json={"system": "deterministic-baseline", "task_ids": ["cite-span-01"]},
        )
        assert created.status_code == 200, created.text
        run_id = created.json()["run"]["run_id"]

        payload = client.get("/api/v1/operations/summary").json()
        latest = payload["evaluation"]["latest_run"]
        assert latest["run_id"] == run_id
        assert latest["n_tasks"] == 1
        assert latest["usage"]["latency_ms"] >= 0
        assert payload["evaluation"]["history"][-1]["run_id"] == run_id
        # One task is far below the gate's minimum: it must say "inconclusive", not "pass".
        assert payload["evaluation"]["regression"]["status"] in {
            "not_enough_runs",
            "inconclusive",
        }

        areas = {row["area"]: row for row in payload["readiness"]}
        assert areas["Evaluation"]["status"] in {"partial", "attention", "ready"}
    finally:
        reset_settings_cache()


def test_evaluation_only_endpoint_matches_the_summary(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    try:
        only = client.get("/api/v1/operations/evaluation")
        assert only.status_code == 200
        full = client.get("/api/v1/operations/summary").json()["evaluation"]
        assert only.json()["suite"]["digest"] == full["suite"]["digest"]
        assert only.json()["review_queue"] == full["review_queue"]
    finally:
        reset_settings_cache()


def test_history_limit_is_validated(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    try:
        assert client.get("/api/v1/operations/summary?history_limit=0").status_code == 422
        assert client.get("/api/v1/operations/summary?history_limit=500").status_code == 422
        assert client.get("/api/v1/operations/summary?history_limit=3").status_code == 200
    finally:
        reset_settings_cache()
