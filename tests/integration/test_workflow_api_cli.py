"""Integration: the workflow surface over the REST API and the CLI (offline, fixtures only).

The API and the CLI construct their own MCP gateway; these tests replace that wiring with
the fixture gateway and searcher so nothing here reaches the network or a compute service.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from typer.testing import CliRunner
from workflow_support import empty_gateway, empty_searcher, gateway, searcher_with_evidence, service

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app


def _patch_service(monkeypatch, settings, session_factory=None):  # type: ignore[no-untyped-def]
    """Replace the live MCP wiring with the fixture gateway, per request."""

    def factory(db_session, _settings=None):  # type: ignore[no-untyped-def]
        return service(settings, db_session, searcher=searcher_with_evidence(), gw=gateway())

    import enzyme_x.api.routes as routes
    import enzyme_x.cli.main as cli

    monkeypatch.setattr(routes, "_workflow_service", factory)
    monkeypatch.setattr(cli, "_workflow_service", factory)
    if session_factory is not None:
        engine = session_factory.kw["bind"]
        monkeypatch.setattr(
            cli, "_session_factory", lambda _settings=None: (engine, session_factory)
        )
    return factory


def test_api_creates_a_workflow_session_and_exposes_the_dossier(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    _patch_service(monkeypatch, settings, session_factory)
    client = TestClient(create_app(settings=settings, session_factory=session_factory))

    catalog = client.get("/api/v1/research/workflows")
    assert catalog.status_code == 200
    body = catalog.json()
    assert body["count"] == 10
    keys = {item["key"] for item in body["items"]}
    assert body["default"] in keys

    one = client.get("/api/v1/research/workflows/single_protein_dossier")
    assert one.status_code == 200
    assert one.json()["requires"] == ["protein"]

    unknown = client.get("/api/v1/research/workflows/not_a_workflow")
    assert unknown.status_code == 400

    created = client.post(
        "/api/v1/research/sessions",
        json={
            "objective": "What is known about P44444?",
            "workflow": "single_protein_dossier",
            "approver": "operator-api",
            "inputs": {"protein": "P44444", "target": "tpa_release"},
        },
    )
    assert created.status_code == 201, created.text
    payload = created.json()
    session_id = payload["id"]
    assert payload["workflow"]["workflow"] == "single_protein_dossier"
    assert payload["workflow"]["stages"]
    assert payload["status"] in {"created", "initializing"}

    # The very same EGIR endpoints keep working for a workflow session.
    run = client.post(f"/api/v1/research/sessions/{session_id}/run", json={"max_iterations": 1})
    assert run.status_code == 200, run.text
    assert run.json()["current_iteration"] == 1

    workflow = client.get(f"/api/v1/research/sessions/{session_id}/workflow")
    assert workflow.status_code == 200
    state = workflow.json()
    assert state["workflow"]["type"] == "single_protein_dossier"
    assert state["workflow"]["stage_status"]["synthesis"] in {"completed", "blocked"}
    assert state["ledger"]["iteration"] == 1

    dossier = client.get(f"/api/v1/research/sessions/{session_id}/dossier")
    assert dossier.status_code == 200
    assert dossier.json()["verified"] is True
    assert dossier.json()["dossier"]["objective"]

    report = client.get(
        f"/api/v1/research/sessions/{session_id}/report", params={"include_dossier": "false"}
    )
    assert report.status_code == 200
    assert report.json()["dossier"]["available"] is False

    iterations = client.get(f"/api/v1/research/sessions/{session_id}/iterations")
    assert iterations.status_code == 200
    assert len(iterations.json()) == 1


def test_api_records_a_named_approval_and_resumes(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    _patch_service(monkeypatch, settings, session_factory)
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    created = client.post(
        "/api/v1/research/sessions",
        json={
            "objective": "Does ESM2 beat the baseline?",
            "workflow": "representation_ablation",
            "approver": "operator-api",
            "inputs": {"dataset": "ds-1", "target": "tpa_release"},
        },
    )
    session_id = created.json()["id"]

    # Without an ml_training approval the iteration stops and the session pauses.
    first = client.post(f"/api/v1/research/sessions/{session_id}/run", json={"max_iterations": 1})
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "paused"
    status = client.get(f"/api/v1/research/sessions/{session_id}/workflow").json()
    assert status["workflow"]["stop_reason"] == "approval_unavailable"
    assert status["workflow"]["approval_missing"] == ["ml_training"]

    # An agent may not approve; the request must name a human.
    refused = client.post(
        f"/api/v1/research/sessions/{session_id}/approvals",
        json={"kind": "ml_training", "approver": ""},
    )
    assert refused.status_code == 400

    # A run-kind approval is never accepted through the approval endpoint.
    protected = client.post(
        f"/api/v1/research/sessions/{session_id}/approvals",
        json={"kind": "run", "approver": "operator-api"},
    )
    assert protected.status_code == 400

    approved = client.post(
        f"/api/v1/research/sessions/{session_id}/approvals",
        json={"kind": "ml_training", "approver": "operator-api", "resume": True},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["approval"]["approved_by"] == "operator-api"
    assert approved.json()["run"]["status"] in {"completed", "completed_with_limitations"}
    dossier = client.get(f"/api/v1/research/sessions/{session_id}/dossier").json()
    metrics = [item for item in dossier["dossier"]["quantitative_results"] if item["metric"]]
    assert metrics, "an approved training run reports its metric with a denominator"
    assert all(item["denominator"] for item in metrics)


def test_api_pause_and_resume_use_the_egir_lifecycle(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    _patch_service(monkeypatch, settings, session_factory)
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    session_id = client.post(
        "/api/v1/research/sessions",
        json={
            "objective": "Which measurements exist for P44444?",
            "workflow": "candidate_enzyme_evidence_audit",
            "approver": "operator-api",
            "inputs": {"protein": "P44444", "target": "tpa_release"},
        },
    ).json()["id"]

    paused = client.post(f"/api/v1/research/sessions/{session_id}/pause")
    assert paused.status_code == 200
    assert paused.json()["status"] == "paused"

    resumed = client.post(
        f"/api/v1/research/sessions/{session_id}/resume", json={"max_iterations": 1}
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["session"]["current_iteration"] == 1

    cancelled = client.post(
        f"/api/v1/research/sessions/{session_id}/cancel", json={"reason": "scope changed"}
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"


def test_cli_lists_shows_and_reports_a_workflow(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    factory = _patch_service(monkeypatch, settings, session_factory)
    runner = CliRunner()

    listed = runner.invoke(cli_app, ["research", "workflow", "list"])
    assert listed.exit_code == 0, listed.output
    assert "petase_literature_landscape" in listed.output
    assert "default" in listed.output

    listed_json = runner.invoke(cli_app, ["research", "workflow", "list", "--json"])
    assert listed_json.exit_code == 0
    assert json.loads(listed_json.output)["count"] == 10

    shown = runner.invoke(
        cli_app, ["research", "workflow", "show", "dataset_quality_investigation", "--json"]
    )
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.output)["requires"] == ["dataset"]

    bad = runner.invoke(cli_app, ["research", "workflow", "show", "nope"])
    assert bad.exit_code == 1

    with session_factory() as cli_session:
        svc = factory(cli_session)
        created = svc.create_session(
            "Is the TPA dataset fit for modelling?",
            workflow="dataset_quality_investigation",
            approver="operator-cli",
            inputs={"dataset": "ds-1", "target": "tpa_release"},
        )
        session_id = created["session_id"]
        svc.run(session_id, max_iterations=1)

    status = runner.invoke(cli_app, ["research", "workflow", "status", session_id])
    assert status.exit_code == 0, status.output
    assert "dataset_model_audit" in status.output

    stages = runner.invoke(cli_app, ["research", "workflow", "stages", session_id])
    assert stages.exit_code == 0
    assert json.loads(stages.output)["workflow"] == "dataset_quality_investigation"

    dossier = runner.invoke(cli_app, ["research", "workflow", "dossier", session_id, "--json"])
    assert dossier.exit_code == 0, dossier.output
    payload = json.loads(dossier.output)
    assert payload["dossier_id"].startswith("dossier-")
    assert payload["checksum"]

    out_dir = settings.data_dir / "cli-dossier"
    written = runner.invoke(
        cli_app,
        ["research", "workflow", "dossier", session_id, "--out", str(out_dir / "copy.json")],
    )
    assert written.exit_code == 0, written.output
    stored = json.loads((out_dir / "copy.json").read_text(encoding="utf-8"))
    assert stored["checksum"] == payload["checksum"]

    report = runner.invoke(cli_app, ["research", "workflow", "report", session_id, "--no-dossier"])
    assert report.exit_code == 0, report.output
    assert "workflow" in json.loads(report.output)

    report_path = settings.data_dir / "report.json"
    to_file = runner.invoke(
        cli_app, ["research", "workflow", "report", session_id, "--out", str(report_path)]
    )
    assert to_file.exit_code == 0, to_file.output
    assert json.loads(report_path.read_text(encoding="utf-8"))["session_status"]

    compared = runner.invoke(cli_app, ["research", "workflow", "compare", session_id, session_id])
    assert compared.exit_code == 0, compared.output
    assert "workflow" in json.loads(compared.output)


def test_cli_refuses_an_unknown_workflow(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    _patch_service(monkeypatch, settings, session_factory)
    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        [
            "research",
            "workflow",
            "start",
            "Do something undefined",
            "--workflow",
            "not_a_workflow",
            "--no-run",
        ],
    )
    assert result.exit_code == 1
    assert "Error" in result.output


def test_cli_start_and_resume_with_an_approval(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    _patch_service(monkeypatch, settings, session_factory)
    runner = CliRunner()
    started = runner.invoke(
        cli_app,
        [
            "research",
            "workflow",
            "start",
            "Does ESM2 beat the baseline?",
            "--workflow",
            "representation_ablation",
            "--dataset",
            "ds-1",
            "--target",
            "tpa_release",
            "--approver",
            "operator-cli",
            "--iterations",
            "1",
            "--json",
        ],
    )
    assert started.exit_code == 0, started.output
    payload = json.loads(started.output)
    assert payload["status"] == "paused"
    assert payload["workflow"]["stop_reason"] == "approval_unavailable"
    session_id = payload["session"]["session_id"]

    approved = runner.invoke(
        cli_app,
        ["research", "workflow", "approve", session_id, "ml_training", "operator-cli"],
    )
    assert approved.exit_code == 0, approved.output
    body = json.loads(approved.output)
    assert body["approval"]["approved_by"] == "operator-cli"
    assert body["approval"]["kind"] == "ml_training"
    resumed = body["run"]
    assert resumed["workflow"]["stage_status"]["execution"] == "completed"
    assert resumed["workflow"]["stop_reason"] != "approval_unavailable"
    assert resumed["status"] in {"completed", "completed_with_limitations"}


def test_cli_no_evidence_run_reports_the_limitation(
    settings, session_factory, db, seeded_protein, monkeypatch
) -> None:
    import enzyme_x.cli.main as cli

    engine = session_factory.kw["bind"]
    monkeypatch.setattr(cli, "_session_factory", lambda _settings=None: (engine, session_factory))
    monkeypatch.setattr(
        cli,
        "_workflow_service",
        lambda db_session, _settings=None: service(
            settings, db_session, searcher=empty_searcher(), gw=empty_gateway()
        ),
    )
    runner = CliRunner()
    started = runner.invoke(
        cli_app,
        [
            "research",
            "workflow",
            "start",
            "Which PETase claims exist?",
            "--workflow",
            "petase_literature_landscape",
            "--protein",
            "P44444",
            "--iterations",
            "1",
            "--json",
        ],
    )
    assert started.exit_code == 0, started.output
    payload = json.loads(started.output)
    assert payload["workflow"]["stop_reason"] == "evidence_insufficient"
    session_id = payload["session"]["session_id"]

    dossier = runner.invoke(cli_app, ["research", "workflow", "dossier", session_id])
    assert dossier.exit_code == 0, dossier.output
    assert "limitation" in dossier.output
    assert "no verified claim" in dossier.output
