"""Production surface of the harness: readiness, redaction, timeline, approvals, artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzyme_x.database.harness_models import HarnessToolInvocation
from enzyme_x.harness import production
from enzyme_x.harness.contracts import HarnessRunState
from enzyme_x.harness.errors import HarnessStateError
from enzyme_x.harness.service import HarnessService


def _run(db, settings, egir_session, **kwargs):  # type: ignore[no-untyped-def]
    service = HarnessService(db, settings)
    run = service.create_run(
        kwargs.pop("objective", "Audit the session offline"),
        session_id=egir_session.id,
        steps=[
            {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
            {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 3}},
        ],
        **kwargs,
    )
    return service, run


# --------------------------------------------------------------------------- health


def test_health_reports_every_check_with_a_remediation(db, settings) -> None:
    health = production.harness_health(db, settings)
    assert health["status"] in {"ready", "degraded", "unavailable"}
    names = {check["name"] for check in health["checks"]}
    assert {"harness_enabled", "database", "engines", "checkpoints", "policy", "mcp"} <= names
    assert health["database_ready"] is True
    assert "deterministic" in health["engines_available"]
    for check in health["checks"]:
        assert check["status"] in {"ok", "degraded", "failed", "unknown"}
        if check["status"] != "ok":
            assert check["remediation"], "a non-ok check must say what to do about it"


def test_health_is_unavailable_when_the_harness_is_disabled(db, settings) -> None:
    settings.harness_enabled = False
    health = production.harness_health(db, settings)
    assert health["status"] == "unavailable"
    enabled = next(check for check in health["checks"] if check["name"] == "harness_enabled")
    assert enabled["status"] == "failed"
    assert "ENZYME_X_HARNESS_ENABLED" in (enabled["remediation"] or "")


def test_health_survives_an_unreachable_database(settings) -> None:
    class Broken:
        def execute(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("(sqlite3.OperationalError) no such table: harness_runs")

    health = production.harness_health(Broken(), settings)
    assert health["status"] == "unavailable"
    assert health["database_ready"] is False


# --------------------------------------------------------------------------- models


def test_model_catalogue_never_carries_a_credential(db, settings, monkeypatch) -> None:
    settings.agent_harness_providers = json.dumps(
        [
            {
                "name": "local",
                "kind": "openai_compatible",
                "base_url_env": "LOCAL_LLM_BASE_URL",
                "api_key_env": "LOCAL_LLM_API_KEY",
            }
        ]
    )
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://localhost:8080/v1")

    catalogue = production.model_catalogue(settings)
    text = json.dumps(catalogue)
    assert "sk-super-secret-value" not in text
    assert "LOCAL_LLM_API_KEY" in text, "the env var name is what an operator needs"
    assert catalogue["providers_configured"] == 1
    assert catalogue["offline"] is False
    provider = next(item for item in catalogue["providers"] if item["name"] == "local")
    assert provider["api_key_present"] is True
    assert provider["base_url_configured"] is True


def test_model_catalogue_is_honest_about_being_offline(settings, monkeypatch) -> None:
    settings.agent_harness_providers = None
    monkeypatch.delenv("ENZYME_X_LLM_API_KEY", raising=False)
    monkeypatch.delenv("ENZYME_X_LLM_BASE_URL", raising=False)
    catalogue = production.model_catalogue(settings)
    assert catalogue["offline"] is True
    assert catalogue["providers_configured"] == 0
    assert any("deterministic engine needs no provider" in note for note in catalogue["notes"])


# ------------------------------------------------------------------------- timeline


def test_timeline_is_scoped_to_one_run(db, settings, egir_session) -> None:
    service, first = _run(db, settings, egir_session)
    service.execute(first.run_id)
    _, second = _run(db, settings, egir_session, objective="Second run, same session")
    service.execute(second.run_id)

    timeline = production.run_timeline(db, first.run_id)
    assert timeline["run_id"] == first.run_id
    assert timeline["events"], "a run always records at least its creation"
    for event in timeline["events"]:
        assert event["payload"].get("run_id", first.run_id) == first.run_id
    assert [step["step_key"] for step in timeline["steps"]] == ["overview", "gaps"]
    # Enums are values in a payload, never ``StepStatus.COMPLETED``.
    assert all(step["status"] == "completed" for step in timeline["steps"])
    assert all(step["gate"] == "allow" for step in timeline["steps"])
    assert timeline["resumable"] is False
    assert timeline["tool_calls"] and all(
        call["output_checksum"] for call in timeline["tool_calls"]
    )


def test_timeline_of_a_missing_run_is_a_typed_error(db) -> None:
    from enzyme_x.core.exceptions import NotFoundError

    with pytest.raises(NotFoundError):
        production.run_timeline(db, "does-not-exist")


# ------------------------------------------------------------------------ lifecycle


def test_pause_stops_a_run_and_keeps_it_resumable(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    paused = production.pause(service, run.run_id, reason="operator lunch", actor="alice")
    assert paused.state is HarnessRunState.PAUSED
    timeline = production.run_timeline(db, run.run_id)
    assert any(event["event_type"] == "harness_run_paused" for event in timeline["events"])
    assert timeline["resumable"] is True

    resumed = service.resume(run.run_id)
    assert resumed.state is HarnessRunState.COMPLETED


def test_a_terminal_run_cannot_be_paused(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    service.execute(run.run_id)
    with pytest.raises(HarnessStateError):
        production.pause(service, run.run_id)


def test_pause_is_idempotent(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    production.pause(service, run.run_id, actor="alice")
    again = production.pause(service, run.run_id, actor="alice")
    assert again.state is HarnessRunState.PAUSED


# -------------------------------------------------------------------------- report


def test_report_states_provenance_and_non_claims(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    service.execute(run.run_id)
    text = production.render_run_report(db, settings, run.run_id)
    assert run.run_id in text
    assert "## Tool calls and provenance" in text
    assert "evidence_class" in text
    assert "not a scientific claim" in text
    assert "Package:" in text
    assert "research.session_overview" in text
    # The report must not smuggle a credential-looking token in from the environment.
    assert "sk-" not in text


def test_report_of_a_paused_run_says_it_is_paused(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    production.pause(service, run.run_id, reason="awaiting a curator", actor="alice")
    text = production.render_run_report(db, settings, run.run_id)
    assert "- **State:** paused" in text
    assert "harness_run_paused" in text


# ----------------------------------------------------------------------- approvals


def test_approval_queue_is_empty_for_a_completed_run(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    service.execute(run.run_id)
    queue = production.approval_queue(db)
    assert queue["count"] == 0
    assert queue["notes"]


def test_reject_records_a_decision_and_blocks_the_step(
    db, settings, egir_session, staged_claim
) -> None:
    service = HarnessService(db, settings)
    run = service.create_run(
        "Apply an approved claim",
        session_id=egir_session.id,
        steps=[
            {
                "step_key": "apply",
                "tool": "evidence.apply_claim",
                "arguments": {"claim_id": staged_claim.id},
            }
        ],
    )
    waiting = service.execute(run.run_id)
    assert waiting.state is HarnessRunState.AWAITING_APPROVAL
    queue = production.approval_queue(db)
    assert queue["count"] >= 1
    item = next(entry for entry in queue["items"] if entry["run_id"] == run.run_id)
    assert item["step_key"] == "apply"
    assert item["risk"] == "governance_gated"
    assert item["tool"] == "evidence.apply_claim"

    rejected = production.reject_step(
        service, run.run_id, "apply", actor="curator", rationale="claim not verified yet"
    )
    step = next(step for step in rejected.steps if step.step_key == "apply")
    assert step.status.value == "blocked"
    assert rejected.pending_step is None
    assert rejected.state is HarnessRunState.PAUSED
    assert production.approval_queue(db)["count"] == 0
    timeline = production.run_timeline(db, run.run_id)
    assert any(event["event_type"] == "harness_step_rejected" for event in timeline["events"])


def test_reject_requires_a_named_actor(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    with pytest.raises(HarnessStateError):
        production.reject_step(service, run.run_id, "overview", actor="  ")


# ----------------------------------------------------------------------- artefacts


def _record_artifact(db, settings, run_id: str, location: str, name: str = "trace.json") -> None:
    row = HarnessToolInvocation(
        run_id=run_id,
        execution_id=f"exec-{name}",
        tool_name="research.session_overview",
        service="enzyme_x.research.orchestrator",
        status="completed",
        artifacts=[{"name": name, "sha256": "a" * 64, "bytes": 12, "location": location}],
        parameters={},
        limitations=[],
    )
    db.add(row)
    db.commit()


def test_artefacts_outside_the_data_directory_are_metadata_only(
    db, settings, egir_session, tmp_path: Path
) -> None:
    service, run = _run(db, settings, egir_session)
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("private", encoding="utf-8")
    _record_artifact(db, settings, run.run_id, str(outside))

    index = production.artefact_index(db, settings, run.run_id)
    assert index["count"] == 1
    assert index["items"][0]["downloadable"] is False
    with pytest.raises(HarnessStateError):
        production.resolve_artefact(db, settings, run.run_id, "trace.json")


def test_artefacts_inside_the_data_directory_are_downloadable(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    root = Path(settings.data_dir)
    target = root / "harness" / "artifacts" / "trace.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"ok": true}', encoding="utf-8")
    _record_artifact(db, settings, run.run_id, str(target))

    index = production.artefact_index(db, settings, run.run_id)
    assert index["items"][0]["downloadable"] is True
    resolved = production.resolve_artefact(db, settings, run.run_id, "trace.json")
    assert resolved == target.resolve()


def test_missing_artefact_is_a_typed_error(db, settings, egir_session) -> None:
    from enzyme_x.core.exceptions import NotFoundError

    _, run = _run(db, settings, egir_session)
    with pytest.raises(NotFoundError):
        production.resolve_artefact(db, settings, run.run_id, "nope.json")


# ---------------------------------------------------------------------------- MCP


def test_mcp_status_lists_servers_without_secrets(settings) -> None:
    status = production.mcp_status(settings)
    assert "sk-" not in json.dumps(status)
    if status["servers"]:
        names = {server["name"] for server in status["servers"]}
        assert "evidence" in names
        for server in status["servers"]:
            assert server["transports"]
            assert server["tools"] >= 0
    else:
        # A registry that cannot be built (an optional import missing) is reported with a reason;
        # it must never look like "this deployment serves no MCP servers".
        assert status.get("error"), "an empty catalogue must explain itself"


def test_mcp_status_never_raises_on_a_broken_configuration(settings) -> None:
    settings.mcp_external_servers = "{not json"
    status = production.mcp_status(settings)
    assert isinstance(status["servers"], list)
    if status["servers"] == []:
        assert status["error"], "an empty catalogue must explain itself"
    assert "sk-" not in json.dumps(status)


# ------------------------------------------------------------------------ metrics


def test_prometheus_lines_are_counts_only(db, settings, egir_session) -> None:
    service, run = _run(db, settings, egir_session)
    service.execute(run.run_id)
    text = "\n".join(production.prometheus_lines(db))
    assert 'enzyme_x_harness_runs{state="completed"}' in text
    assert "enzyme_x_harness_tool_calls_total" in text
    assert "enzyme_x_harness_ready 1" in text
    assert "Audit the session" not in text, "an objective must never reach the exporter"


def test_prometheus_lines_survive_a_broken_database() -> None:
    class Broken:
        def execute(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("no such table")

        def scalar(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("no such table")

    text = "\n".join(production.prometheus_lines(Broken()))
    assert "enzyme_x_harness_ready 0" in text
    assert "unavailable" in text


# ---------------------------------------------------------------------- requirements


def test_requirements_state_what_is_actually_installed(settings) -> None:
    payload = production.requirements_for(settings)
    assert payload["core"]["installed"] is True
    assert isinstance(payload["optional_packages"], dict)
    assert payload["optional_packages"]["torch"] in {True, False}
    engines = {item["engine"]: item for item in payload["engines"]}
    assert engines["deterministic"]["available"] is True
