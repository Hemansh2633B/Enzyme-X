"""Integration: harness REST API + CLI over one EGIR session (offline)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.core.enums import ResearchSessionState
from enzyme_x.database.models import Experiment
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.harness.contracts import HarnessRunState


@pytest.fixture()
def client(settings, session_factory):
    return TestClient(create_app(settings=settings, session_factory=session_factory))


def test_api_capabilities_and_tools(client) -> None:
    caps = client.get("/api/v1/harness/capabilities")
    assert caps.status_code == 200
    body = caps.json()
    engines = {engine["engine"]: engine for engine in body["engines"]}
    assert engines["deterministic"]["available"] is True
    assert "tools" in body and body["tools"]
    tools = client.get("/api/v1/harness/tools")
    assert tools.status_code == 200
    names = {tool["name"] for tool in tools.json()}
    assert "research.session_overview" in names
    assert "evidence.apply_claim" in names


def test_api_run_lifecycle(client, egir_session, staged_claim, db) -> None:
    created = client.post(
        "/api/v1/harness/runs",
        json={
            "session_id": egir_session.id,
            "objective": "Audit and verify through the API",
            "actor": "api-test",
        },
    )
    assert created.status_code == 201, created.text
    run = created.json()
    assert run["state"] == HarnessRunState.CREATED.value
    assert run["engine"] == "deterministic"

    executed = client.post(f"/api/v1/harness/runs/{run['run_id']}/execute")
    assert executed.status_code == 200, executed.text
    body = executed.json()
    assert body["state"] == HarnessRunState.COMPLETED.value
    assert body["steps"]
    assert body["invocations"]
    assert body["checkpoint_sequence"] >= 1

    fetched = client.get(f"/api/v1/harness/runs/{run['run_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == run["run_id"]

    listed = client.get("/api/v1/harness/runs", params={"session_id": egir_session.id})
    assert listed.status_code == 200
    assert any(item["run_id"] == run["run_id"] for item in listed.json())
    db.expire_all()
    assert db.get(CandidateClaim, staged_claim.id).status == "verified"


def test_api_refuses_agent_review_then_a_human_unblocks_the_apply(
    client, egir_session, staged_claim, db
) -> None:
    """A harness run is an agent: it may apply an approved claim, never approve one.

    Before Milestone 11 the run's own step approval stood in for a reviewer. It no longer
    does: the policy layer refuses ``evidence.review_claim`` for an agent, the run fails
    closed, and the claim is left untouched. The human reviews through the governance route,
    and only then can a run apply it.
    """

    created = client.post(
        "/api/v1/harness/runs",
        json={
            "session_id": egir_session.id,
            "objective": "Promote a claim via the API",
            "steps": [
                {
                    "step_key": "verify",
                    "tool": "research.verify_claim",
                    "arguments": {"claim_id": staged_claim.id},
                },
                {
                    "step_key": "review",
                    "tool": "evidence.review_claim",
                    "arguments": {"claim_id": staged_claim.id, "action": "accepted"},
                },
                {
                    "step_key": "apply",
                    "tool": "evidence.apply_claim",
                    "arguments": {"claim_id": staged_claim.id},
                },
            ],
        },
    )
    run_id = created.json()["run_id"]
    blocked = client.post(f"/api/v1/harness/runs/{run_id}/execute").json()
    assert blocked["state"] != HarnessRunState.COMPLETED.value
    detail = client.get(f"/api/v1/harness/runs/{run_id}").text
    assert "trusted_write_denied" in detail
    assert db.query(Experiment).count() == 0
    db.expire_all()
    assert db.get(CandidateClaim, staged_claim.id).status != "approved"

    reviewed = client.post(
        f"/api/v1/research/claims/{staged_claim.id}/review",
        json={
            "reviewer": "reviewer-a",
            "action": "accepted",
            "rationale": "checked against the source table",
        },
    )
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()["new_status"] == "approved"

    second = client.post(
        "/api/v1/harness/runs",
        json={
            "session_id": egir_session.id,
            "objective": "Apply the human-approved claim",
            "steps": [
                {
                    "step_key": "apply",
                    "tool": "evidence.apply_claim",
                    "arguments": {"claim_id": staged_claim.id},
                }
            ],
        },
    )
    second_id = second.json()["run_id"]
    paused = client.post(f"/api/v1/harness/runs/{second_id}/execute").json()
    assert paused["state"] == HarnessRunState.AWAITING_APPROVAL.value
    assert paused["pending_step"] == "apply"
    approved = client.post(
        f"/api/v1/harness/runs/{second_id}/steps/apply/approve",
        json={"actor": "curator", "rationale": "apply the verified claim"},
    )
    assert approved.status_code == 200, approved.text
    promoted = client.post(f"/api/v1/harness/runs/{second_id}/resume").json()
    assert promoted["state"] == HarnessRunState.COMPLETED.value
    db.expire_all()
    assert db.query(Experiment).count() == 1


def test_api_error_mapping(client, egir_session) -> None:
    missing = client.post(
        "/api/v1/harness/runs",
        json={"session_id": "nope", "objective": "missing session"},
    )
    assert missing.status_code == 404
    bad_engine = client.post(
        "/api/v1/harness/runs",
        json={"session_id": egir_session.id, "objective": "bad", "engine": "quantum"},
    )
    assert bad_engine.status_code == 400
    run_id = client.post(
        "/api/v1/harness/runs",
        json={"session_id": egir_session.id, "objective": "terminal check"},
    ).json()["run_id"]
    client.post(f"/api/v1/harness/runs/{run_id}/execute")
    again = client.post(f"/api/v1/harness/runs/{run_id}/execute")
    assert again.status_code == 409


def _cli_env(tmp_path, database_url: str) -> dict[str, str]:
    return {
        "ENZYME_X_DATA_DIR": str(tmp_path / "data"),
        "ENZYME_X_DATABASE_URL": database_url,
        "ENZYME_X_ENVIRONMENT": "test",
    }


def test_cli_harness_commands(settings, egir_session, staged_claim, tmp_path, monkeypatch) -> None:
    env = _cli_env(tmp_path, settings.database_url or "")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runner = CliRunner()

    caps = runner.invoke(cli_app, ["harness", "capabilities", "--json"], env=env)
    assert caps.exit_code == 0, caps.output
    payload = json.loads(caps.output)
    assert any(engine["engine"] == "deterministic" for engine in payload["engines"])

    tools = runner.invoke(cli_app, ["harness", "tools", "--json"], env=env)
    assert tools.exit_code == 0, tools.output
    names = {tool["name"] for tool in json.loads(tools.output)}
    assert "research.session_overview" in names

    run = runner.invoke(
        cli_app,
        ["harness", "run", egir_session.id, "--json", "--actor", "cli-test"],
        env=env,
    )
    assert run.exit_code == 0, run.output
    body = json.loads(run.output)
    assert body["state"] == HarnessRunState.COMPLETED.value
    run_id = body["run_id"]

    status = runner.invoke(cli_app, ["harness", "status", run_id], env=env)
    assert status.exit_code == 0, status.output
    assert run_id in status.output

    listed = runner.invoke(
        cli_app, ["harness", "runs", "--session", egir_session.id, "--json"], env=env
    )
    assert listed.exit_code == 0, listed.output
    assert run_id in {item["run_id"] for item in json.loads(listed.output)}


def test_cli_approval_flow(settings, egir_session, staged_claim, tmp_path, monkeypatch) -> None:
    env = _cli_env(tmp_path, settings.database_url or "")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runner = CliRunner()
    run = runner.invoke(
        cli_app,
        [
            "harness",
            "run",
            egir_session.id,
            "--json",
            "--step",
            f"apply=evidence.apply_claim:{json.dumps({'claim_id': staged_claim.id})}",
        ],
        env=env,
    )
    assert run.exit_code == 0, run.output
    body = json.loads(run.output)
    assert body["state"] == HarnessRunState.AWAITING_APPROVAL.value
    assert body["pending_step"] == "apply"

    approve = runner.invoke(
        cli_app,
        ["harness", "approve", body["run_id"], "apply", "--actor", "curator"],
        env=env,
    )
    assert approve.exit_code == 0, approve.output

    resumed = runner.invoke(cli_app, ["harness", "resume", body["run_id"], "--json"], env=env)
    assert resumed.exit_code == 0, resumed.output
    final = json.loads(resumed.output)
    # Application fails cleanly: the claim was never verified in this plan, so
    # governance refuses and the run reports the failure instead of promoting.
    assert final["state"] in {
        HarnessRunState.FAILED.value,
        HarnessRunState.COMPLETED_WITH_LIMITATIONS.value,
    }


def test_cli_rejects_terminal_session(settings, egir_session, tmp_path, monkeypatch, db) -> None:
    egir_session.status = ResearchSessionState.COMPLETED.value
    db.commit()
    env = _cli_env(tmp_path, settings.database_url or "")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    result = CliRunner().invoke(cli_app, ["harness", "run", egir_session.id], env=env)
    assert result.exit_code == 1
    assert "terminal" in result.output.lower()
