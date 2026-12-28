"""Integration: the production harness surface over HTTP and the CLI (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.harness.contracts import HarnessRunState

READ_ONLY_STEPS = [
    {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
    {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 3}},
]


@pytest.fixture()
def client(settings, session_factory):
    return TestClient(create_app(settings=settings, session_factory=session_factory))


def _create(client: TestClient, session_id: str, steps=None):  # type: ignore[no-untyped-def]
    created = client.post(
        "/api/v1/harness/runs",
        json={
            "session_id": session_id,
            "objective": "Audit the session with offline tools",
            "steps": steps if steps is not None else READ_ONLY_STEPS,
        },
    )
    assert created.status_code == 201, created.text
    return created.json()


def test_api_health_models_requirements_and_metrics(client, settings) -> None:
    health = client.get("/api/v1/harness/health")
    assert health.status_code == 200, health.text
    body = health.json()
    assert body["status"] in {"ready", "degraded", "unavailable"}
    assert body["database_ready"] is True
    assert any(check["name"] == "engines" for check in body["checks"])

    models = client.get("/api/v1/harness/models")
    assert models.status_code == 200
    assert "providers" in models.json()
    assert "api_key_env" in json.dumps(models.json())

    requirements = client.get("/api/v1/harness/requirements")
    assert requirements.status_code == 200
    assert requirements.json()["core"]["installed"] is True

    servers = client.get("/api/v1/harness/mcp/servers")
    assert servers.status_code == 200
    assert servers.json()["servers"], "first-party MCP servers are registered"

    # A benchmark proves the exporter carries harness counters; it is not a load test.
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "enzyme_x_harness_tool_calls_total" in metrics.text
    assert "enzyme_x_harness_ready" in metrics.text
    assert "Audit the session" not in metrics.text


def test_api_run_events_report_and_artifacts(client, egir_session) -> None:
    run = _create(client, egir_session.id)
    executed = client.post(f"/api/v1/harness/runs/{run['run_id']}/execute")
    assert executed.status_code == 200, executed.text
    assert executed.json()["state"] == HarnessRunState.COMPLETED.value

    timeline = client.get(f"/api/v1/harness/runs/{run['run_id']}/events")
    assert timeline.status_code == 200
    body = timeline.json()
    assert body["run_id"] == run["run_id"]
    assert body["events"], "a run records its creation and state changes"
    assert [step["step_key"] for step in body["steps"]] == ["overview", "gaps"]
    assert body["tool_calls"] and body["tool_calls"][0]["output_checksum"]

    report = client.get(f"/api/v1/harness/runs/{run['run_id']}/report")
    assert report.status_code == 200
    assert report.headers["content-type"].startswith("text/markdown")
    assert "Tool calls and provenance" in report.text
    assert "not a scientific claim" in report.text

    download = client.get(f"/api/v1/harness/runs/{run['run_id']}/report?download=true")
    assert "attachment" in download.headers.get("content-disposition", "")

    artifacts = client.get(f"/api/v1/harness/runs/{run['run_id']}/artifacts")
    assert artifacts.status_code == 200
    assert artifacts.json()["count"] == 0
    missing = client.get(f"/api/v1/harness/runs/{run['run_id']}/artifacts/nope.bin")
    assert missing.status_code == 404


def test_api_pause_resume_cancel_and_guards(client, egir_session) -> None:
    run = _create(client, egir_session.id)
    paused = client.post(
        f"/api/v1/harness/runs/{run['run_id']}/pause",
        json={"reason": "operator break", "actor": "alice"},
    )
    assert paused.status_code == 200, paused.text
    assert paused.json()["state"] == HarnessRunState.PAUSED.value

    timeline = client.get(f"/api/v1/harness/runs/{run['run_id']}/events").json()
    assert timeline["resumable"] is True
    assert any(event["event_type"] == "harness_run_paused" for event in timeline["events"])

    resumed = client.post(f"/api/v1/harness/runs/{run['run_id']}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["state"] == HarnessRunState.COMPLETED.value

    again = client.post(f"/api/v1/harness/runs/{run['run_id']}/pause")
    assert again.status_code == 409, "a terminal run cannot be paused"

    cancelling = _create(client, egir_session.id)
    cancelled = client.post(
        f"/api/v1/harness/runs/{cancelling['run_id']}/cancel", json={"reason": "no longer needed"}
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == HarnessRunState.CANCELLED.value


def test_api_approval_queue_approve_and_reject(client, egir_session, staged_claim, db) -> None:
    apply_step = [
        {
            "step_key": "verify",
            "tool": "research.verify_claim",
            "arguments": {"claim_id": staged_claim.id},
        },
        {
            "step_key": "apply",
            "tool": "evidence.apply_claim",
            "arguments": {"claim_id": staged_claim.id},
        },
    ]
    run = _create(client, egir_session.id, steps=apply_step)
    waiting = client.post(f"/api/v1/harness/runs/{run['run_id']}/execute").json()
    assert waiting["state"] == HarnessRunState.AWAITING_APPROVAL.value

    queue = client.get("/api/v1/harness/approvals").json()
    item = next(entry for entry in queue["items"] if entry["run_id"] == run["run_id"])
    assert item["step_key"] == "apply"
    assert item["risk"] == "governance_gated"

    refused = client.post(
        f"/api/v1/harness/approvals/{run['run_id']}/apply",
        json={"actor": "curator", "decision": "reject", "rationale": "claim not verified"},
    )
    assert refused.status_code == 200, refused.text
    assert refused.json()["state"] == HarnessRunState.PAUSED.value
    blocked = next(step for step in refused.json()["steps"] if step["step_key"] == "apply")
    assert blocked["status"] == "blocked"
    assert client.get("/api/v1/harness/approvals").json()["count"] == 0

    # The claim must be human-reviewed before an approved apply can promote it.
    reviewed = client.post(
        f"/api/v1/research/claims/{staged_claim.id}/review",
        json={"reviewer": "reviewer-a", "action": "accepted", "rationale": "checked the table"},
    )
    assert reviewed.status_code == 200, reviewed.text

    # A second run applies only: re-verifying after the human review would reset the status.
    # An approval needs a named actor; an anonymous decision is refused, not silently applied.
    second = _create(client, egir_session.id, steps=[apply_step[-1]])
    client.post(f"/api/v1/harness/runs/{second['run_id']}/execute")
    anonymous = client.post(
        f"/api/v1/harness/approvals/{second['run_id']}/apply",
        json={"actor": "", "decision": "approve"},
    )
    assert anonymous.status_code == 422

    approved = client.post(
        f"/api/v1/harness/approvals/{second['run_id']}/apply",
        json={"actor": "curator", "decision": "approve", "rationale": "checked the table"},
    )
    assert approved.status_code == 200, approved.text
    promoted = client.post(f"/api/v1/harness/runs/{second['run_id']}/resume")
    assert promoted.status_code == 200
    assert promoted.json()["state"] == HarnessRunState.COMPLETED.value, promoted.text


def test_api_unknown_run_is_a_404(client) -> None:
    assert client.get("/api/v1/harness/runs/nope/events").status_code == 404
    assert client.get("/api/v1/harness/runs/nope/report").status_code == 404


def _cli_env(tmp_path: Path, database_url: str) -> dict[str, str]:
    return {
        "ENZYME_X_DATA_DIR": str(tmp_path / "data"),
        "ENZYME_X_DATABASE_URL": database_url,
        "ENZYME_X_ENVIRONMENT": "test",
    }


def test_cli_doctor_models_demo_and_report(
    settings, session_factory, tmp_path, monkeypatch
) -> None:
    env = _cli_env(tmp_path, settings.database_url or "")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runner = CliRunner()

    doctor = runner.invoke(cli_app, ["harness", "doctor", "--json"], env=env)
    assert doctor.exit_code == 0, doctor.output
    health = json.loads(doctor.output[doctor.output.index("{") :])
    assert health["status"] in {"ready", "degraded", "unavailable"}
    assert health["database_ready"] is True
    assert health["requirements"]["core"]["installed"] is True

    models = runner.invoke(cli_app, ["harness", "models", "--json"], env=env)
    assert models.exit_code == 0, models.output
    catalogue = json.loads(models.output[models.output.index("{") :])
    assert "offline" in catalogue and "providers" in catalogue
    assert "sk-" not in models.output

    report_path = tmp_path / "demo-report.md"
    demo = runner.invoke(cli_app, ["harness", "demo", "--out", str(report_path)], env=env)
    assert demo.exit_code == 0, demo.output
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")
    assert "## Tool calls and provenance" in text
    assert "not a scientific claim" in text

    board = runner.invoke(cli_app, ["harness", "tui", "--once"], env=env)
    assert board.exit_code == 0, board.output
    assert "Enzyme-X" in board.output
    assert "Approvals" in board.output

    mcp = runner.invoke(cli_app, ["harness", "mcp", "--json"], env=env)
    assert mcp.exit_code == 0, mcp.output
    assert json.loads(mcp.output[mcp.output.index("{") :])["servers"]

    approvals = runner.invoke(cli_app, ["harness", "approvals"], env=env)
    assert approvals.exit_code == 0, approvals.output
    assert "No step is awaiting approval" in approvals.output


def test_cli_pause_resume_reject_and_report(
    settings, session_factory, egir_session, staged_claim, tmp_path, monkeypatch
) -> None:
    env = _cli_env(tmp_path, settings.database_url or "")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runner = CliRunner()

    created = runner.invoke(
        cli_app,
        [
            "harness",
            "run",
            egir_session.id,
            "--json",
            "--step",
            f'apply=evidence.apply_claim:{{"claim_id": "{staged_claim.id}"}}',
        ],
        env=env,
    )
    assert created.exit_code == 0, created.output
    body = json.loads(created.output[created.output.index("{") :])
    run_id = body["run_id"]
    assert body["state"] == HarnessRunState.AWAITING_APPROVAL.value

    queue = runner.invoke(cli_app, ["harness", "approvals", "--json"], env=env)
    assert queue.exit_code == 0, queue.output
    assert run_id in queue.output

    rejected = runner.invoke(
        cli_app,
        ["harness", "reject", run_id, "apply", "--actor", "curator", "--rationale", "no"],
        env=env,
    )
    assert rejected.exit_code == 0, rejected.output
    assert "paused" in rejected.output

    report = runner.invoke(cli_app, ["harness", "report", run_id], env=env)
    assert report.exit_code == 0, report.output
    assert "Harness run report" in report.output

    events = runner.invoke(cli_app, ["harness", "events", run_id, "--json"], env=env)
    assert events.exit_code == 0, events.output
    timeline = json.loads(events.output[events.output.index("{") :])
    assert any(event["event_type"] == "harness_step_rejected" for event in timeline["events"])

    pause = runner.invoke(cli_app, ["harness", "pause", run_id], env=env)
    assert pause.exit_code == 0, pause.output
    resume = runner.invoke(cli_app, ["harness", "resume", run_id, "--json"], env=env)
    assert resume.exit_code == 0, resume.output
