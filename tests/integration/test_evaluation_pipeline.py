"""End to end: run, store, report, gate, and the CLI/API surfaces over the top."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.config import reset_settings_cache
from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import SystemConfig, SystemOutput
from enzyme_x.evaluation.report import render_markdown, report_json
from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
from enzyme_x.evaluation.semantics import SystemKind
from enzyme_x.evaluation.store import EvaluationStore
from enzyme_x.evaluation.suite import load_suite
from enzyme_x.evaluation.systems import CallableSystem, EvalContext, deterministic_baseline


@pytest.fixture()
def run_output(tmp_path: Path):  # type: ignore[no-untyped-def]
    loaded = load_suite()
    runner = EvaluationRunner(loaded, workspace=tmp_path / "ws")
    return loaded, runner.execute(RunSpec(system=deterministic_baseline(), repetitions=2))


def test_store_round_trip_and_immutability(run_output, tmp_path: Path) -> None:
    _, output = run_output
    store = EvaluationStore(tmp_path / "store")
    path = store.save(output.record, raw=output.raw, report=render_markdown(output.record))
    assert (path / "record.json").is_file()
    assert (path / "report.md").is_file()
    assert list((path / "raw").glob("*.json"))

    loaded = store.load(output.record.manifest.run_id)
    assert loaded.manifest.run_id == output.record.manifest.run_id
    assert len(loaded.results) == 21
    raw = store.load_raw(output.record.manifest.run_id, "cite-span-01")
    assert raw.task_id == "cite-span-01"
    assert raw.claims

    with pytest.raises(DataValidationError):
        store.save(output.record)

    listing = store.list_runs()
    assert listing and listing[0]["run_id"] == output.record.manifest.run_id
    assert store.latest() is not None


def test_store_rejects_path_traversal(run_output, tmp_path: Path) -> None:
    _, output = run_output
    store = EvaluationStore(tmp_path / "store")
    with pytest.raises(DataValidationError):
        store.save(
            output.record.model_copy(
                update={
                    "manifest": output.record.manifest.model_copy(update={"run_id": "../escape"})
                }
            )
        )


def test_report_renders_headline_failures_and_limitations(run_output) -> None:
    loaded, output = run_output
    report = render_markdown(output.record, suite_source=loaded.source)
    assert "# Evaluation report" in report
    assert "policy violations" in report
    assert "## Failures" in report
    assert "## Limitations" in report
    assert "references are not human-signed" in report
    assert loaded.digest[:16] in report

    payload = report_json(output.record)
    assert payload["n_tasks"] == 21
    assert payload["completed"] >= 15
    assert payload["policy_violations"] == []
    assert payload["metrics"]["task_completion"] > 0.5
    assert payload["limitations"]


def test_run_manifest_pins_everything_needed_to_reproduce(run_output) -> None:
    loaded, output = run_output
    manifest = output.record.manifest
    assert manifest.suite_digest == loaded.digest
    assert manifest.task_ids == [task.id for task in loaded.suite.tasks]
    assert set(manifest.access_signatures) == set(manifest.task_ids)
    assert manifest.package_version
    assert manifest.seeds == [0]
    assert manifest.git_commit is None or len(manifest.git_commit) == 40


def test_replay_agreement_is_measured(run_output) -> None:
    _, output = run_output
    assert output.replay
    assert all(len(digests) == 2 for digests in output.replay.values())
    block = output.record.metrics
    assert block is not None
    replay = next(item for item in block.metrics if item.metric.value == "replay_success")
    assert replay.value == 1.0


def test_cli_benchmark_runs_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    try:
        runner = CliRunner()
        result = runner.invoke(cli_app, ["benchmark", "--min-completion", "0.5"])
        assert result.exit_code == 0, result.output
        assert "Evaluation report" in result.output
        assert "policy violations" in result.output

        listing = runner.invoke(cli_app, ["eval", "runs"])
        assert listing.exit_code == 0, listing.output
        assert "Stored evaluation runs" in listing.output

        suite = runner.invoke(cli_app, ["eval", "suite"])
        assert suite.exit_code == 0
        assert "pending_human_review" in suite.output
        assert "comparative labels withheld" in suite.output
    finally:
        reset_settings_cache()


def test_cli_benchmark_respects_min_completion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    try:
        result = CliRunner().invoke(cli_app, ["benchmark", "--min-completion", "0.999"])
        assert result.exit_code == 1
        assert "below --min-completion" in result.output
    finally:
        reset_settings_cache()


def test_cli_gate_between_two_stored_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    try:
        runner = CliRunner()
        first = runner.invoke(
            cli_app, ["eval", "run", "--system", "deterministic-baseline", "--json"]
        )
        assert first.exit_code == 0, first.output
        import json

        baseline_run = json.loads(first.output[first.output.index("{") :])["run"]["run_id"]
        second = runner.invoke(
            cli_app, ["eval", "run", "--system", "deterministic-baseline", "--json"]
        )
        candidate_run = json.loads(second.output[second.output.index("{") :])["run"]["run_id"]

        gate = runner.invoke(
            cli_app,
            ["eval", "gate", "--baseline", baseline_run, "--candidate", candidate_run],
        )
        assert gate.exit_code == 0, gate.output
        assert "decision: pass" in gate.output

        override = runner.invoke(
            cli_app,
            [
                "eval",
                "gate",
                "--baseline",
                baseline_run,
                "--candidate",
                candidate_run,
                "--override-reason",
                "only one of the two flags is given here",
            ],
        )
        assert override.exit_code != 0
    finally:
        reset_settings_cache()


def test_cli_ablation_needs_two_systems(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    try:
        result = CliRunner().invoke(
            cli_app, ["eval", "ablation", "--systems", "deterministic-baseline"]
        )
        assert result.exit_code != 0
    finally:
        reset_settings_cache()


def test_api_exposes_suite_runs_and_report(run_output, tmp_path: Path, monkeypatch) -> None:
    _, output = run_output
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "api-data"))
    reset_settings_cache()
    try:
        store = EvaluationStore(tmp_path / "api-data" / "evaluation")
        store.save(output.record, raw=output.raw, report=render_markdown(output.record))
        client = TestClient(create_app())

        overview = client.get("/api/v1/evaluation")
        assert overview.status_code == 200
        assert overview.json()["n_tasks"] == 21
        assert overview.json()["comparisons_allowed"] is False

        runs = client.get("/api/v1/evaluation/runs")
        assert runs.status_code == 200
        assert runs.json()["count"] == 1

        detail = client.get(f"/api/v1/evaluation/runs/{output.record.manifest.run_id}")
        assert detail.status_code == 200
        assert detail.json()["completed"] >= 15

        report = client.get(f"/api/v1/evaluation/runs/{output.record.manifest.run_id}/report")
        assert report.status_code == 200
        assert "Evaluation report" in report.text

        raw = client.get(
            f"/api/v1/evaluation/runs/{output.record.manifest.run_id}/tasks/cite-span-01"
        )
        assert raw.status_code == 200
        assert raw.json()["claims"]

        missing = client.get("/api/v1/evaluation/runs/run-does-not-exist")
        assert missing.status_code == 404
    finally:
        reset_settings_cache()


def test_api_run_endpoint_uses_the_registry_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "api-data"))
    reset_settings_cache()
    try:
        client = TestClient(create_app())
        rejected = client.post("/api/v1/evaluation/runs", json={"system": "enzyme_x.cli.main:app"})
        assert rejected.status_code == 400
        assert "not registered" in rejected.json()["detail"]

        created = client.post(
            "/api/v1/evaluation/runs",
            json={"system": "deterministic-baseline", "task_ids": ["cite-span-01"]},
        )
        assert created.status_code == 200, created.text
        payload = created.json()
        assert payload["n_tasks"] == 1
        assert payload["run"]["system_id"] == "deterministic-baseline"
    finally:
        reset_settings_cache()


def test_callable_system_errors_are_recorded_not_raised(tmp_path: Path) -> None:
    loaded = load_suite()

    def explode(task, context: EvalContext) -> SystemOutput:  # type: ignore[no-untyped-def]
        raise RuntimeError("provider melted")

    system = CallableSystem(
        SystemConfig(id="fragile", kind=SystemKind.HARNESS, engine="test"), explode
    )
    runner = EvaluationRunner(loaded, workspace=tmp_path / "ws")
    output = runner.execute(
        RunSpec(system=system, task_ids=["cite-span-01", "lit-version-01"], repetitions=1)
    )
    assert len(output.record.results) == 2
    assert all(not score.schema_ok for score in output.record.results)
    assert all(score.notes for score in output.record.results)
    assert any("provider melted" in note for score in output.record.results for note in score.notes)
