"""Failures a human can act on: CLI exit codes, hints, and the API error envelope."""

from __future__ import annotations

import pytest
import typer
from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import _fail, run_cli
from enzyme_x.core.exceptions import (
    ConfigurationError,
    DataValidationError,
    EnzymeXError,
    NotFoundError,
    SourceUnavailableError,
)

# --------------------------------------------------------------------------- exceptions


def test_every_failure_class_carries_a_code_hint_and_exit_code() -> None:
    payload = NotFoundError("dataset", "abc").error_payload()
    assert payload["code"] == "not_found"
    assert payload["exit_code"] == 4
    assert payload["hint"] and "list" in payload["hint"]

    assert ConfigurationError("bad env").error_payload()["exit_code"] == 2
    assert DataValidationError("bad row").error_payload()["exit_code"] == 2
    assert SourceUnavailableError("offline").error_payload()["exit_code"] == 3
    assert EnzymeXError("?").error_payload()["exit_code"] == 1


def test_a_hint_can_be_supplied_per_raise_without_mutating_the_class() -> None:
    exc = DataValidationError("mismatched units", hint="normalise to s^-1 first")
    assert exc.error_payload()["hint"] == "normalise to s^-1 first"
    assert DataValidationError.hint is None


# --------------------------------------------------------------------------- CLI


def test_fail_prints_the_hint_and_sets_the_exit_code(capsys) -> None:
    with pytest.raises(typer.Exit) as raised:
        _fail("port 8000 is in use", hint="try --port 8001", code=3)
    assert raised.value.exit_code == 3
    err = capsys.readouterr().err
    assert "Error: port 8000 is in use" in err
    assert "Hint:  try --port 8001" in err


def test_an_enzyme_x_error_exits_with_its_own_code(monkeypatch, capsys) -> None:
    def boom() -> None:
        raise SourceUnavailableError("uniprot did not answer after 3 retries")

    monkeypatch.setattr("enzyme_x.cli.main.app", boom)
    with pytest.raises(typer.Exit) as raised:
        run_cli()
    assert raised.value.exit_code == 3
    err = capsys.readouterr().err
    assert "uniprot did not answer" in err
    assert "Hint:" in err
    assert "Traceback" not in err


def test_an_unexpected_crash_is_one_line_and_points_at_debug(monkeypatch, capsys) -> None:
    def boom() -> None:
        raise RuntimeError("kaboom\nsecond line")

    monkeypatch.delenv("ENZYME_X_DEBUG", raising=False)
    monkeypatch.setattr("enzyme_x.cli.main.app", boom)
    with pytest.raises(typer.Exit) as raised:
        run_cli()
    assert raised.value.exit_code == 1
    err = capsys.readouterr().err
    assert "unexpected RuntimeError: kaboom" in err
    assert "second line" not in err
    assert "ENZYME_X_DEBUG=1" in err


def test_debug_mode_keeps_the_traceback_for_a_bug_report(monkeypatch) -> None:
    def boom() -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setenv("ENZYME_X_DEBUG", "1")
    monkeypatch.setattr("enzyme_x.cli.main.app", boom)
    with pytest.raises(RuntimeError, match="kaboom"):
        run_cli()


def test_ctrl_c_is_a_cancel_not_a_crash(monkeypatch, capsys) -> None:
    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("enzyme_x.cli.main.app", interrupted)
    with pytest.raises(typer.Exit) as raised:
        run_cli()
    assert raised.value.exit_code == 130
    assert "Cancelled" in capsys.readouterr().err


# --------------------------------------------------------------------------- API


def _client(session_factory) -> TestClient:  # type: ignore[no-untyped-def]
    return TestClient(create_app(session_factory=session_factory), raise_server_exceptions=False)


def test_a_missing_record_is_a_404_with_a_hint(session_factory) -> None:
    response = _client(session_factory).get("/api/v1/harness/runs/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert "does-not-exist" in body["detail"]
    assert body["code"] == "http_404"
    assert "ids are UUIDs" in body["hint"]
    assert "request_id" in body


def test_the_request_id_echoes_so_a_client_can_quote_it(session_factory) -> None:
    response = _client(session_factory).get(
        "/api/v1/harness/runs/nope", headers={"X-Request-ID": "req-42"}
    )
    assert response.json()["request_id"] == "req-42"


def test_an_invalid_body_names_every_bad_field(session_factory) -> None:
    response = _client(session_factory).post("/api/v1/harness/runs", json={"limit": "not-a-number"})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["fields"], "the 422 must say which field was wrong"
    assert body["hint"] and "OpenAPI" in body["hint"]


def test_an_enzyme_x_error_maps_to_http_503_with_its_own_hint(session_factory) -> None:
    app = create_app(session_factory=session_factory)

    @app.get("/api/v1/_probe/upstream")
    def upstream() -> None:
        raise SourceUnavailableError("uniprot did not answer")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/_probe/upstream")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "source_unavailable"
    assert "uniprot did not answer" in body["detail"]
    assert body["hint"]


def test_an_unhandled_error_never_leaks_internals(session_factory) -> None:
    app = create_app(session_factory=session_factory)

    @app.get("/api/v1/_probe/crash")
    def crash() -> None:
        raise RuntimeError("secret path /srv/private/thing.db")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/_probe/crash")
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "internal error; the details are in the server log"
    assert "Traceback" not in response.text
    assert "secret path" not in response.text
