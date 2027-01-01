"""`enzyme-x chat`: the interactive shell must plan freely and execute only with a named human."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace
from typing import Any

from rich.console import Console
from typer.testing import CliRunner

from enzyme_x.cli.main import app as cli_app
from enzyme_x.cli.shell import History, Shell
from enzyme_x.core.exceptions import NotFoundError


class StubOrchestrator:
    def __init__(self) -> None:
        self.plan_calls: list[dict[str, Any]] = []
        self.run_calls: list[dict[str, Any]] = []

    def plan(self, objective: str, **kwargs: Any) -> Any:
        self.plan_calls.append({"objective": objective, **kwargs})
        return SimpleNamespace(
            run_id="wf-stub",
            objective=objective,
            delegations=[
                SimpleNamespace(
                    task_id="t1-literature",
                    role=SimpleNamespace(value="literature_scientist"),
                    output_schema="LiteratureMapPayload",
                )
            ],
        )

    def run(self, objective: str, *, approval: str, **kwargs: Any) -> Any:
        self.run_calls.append({"objective": objective, "approval": approval, **kwargs})
        return SimpleNamespace(
            run_id="wf-ran",
            state=SimpleNamespace(value="completed"),
            nodes=[
                SimpleNamespace(
                    task_id="t1-literature",
                    role=SimpleNamespace(value="literature_scientist"),
                    state=SimpleNamespace(value="completed"),
                    attempts=1,
                )
            ],
            critique=SimpleNamespace(verdict="pass", blocking=[]),
            synthesis=None,
            limitations=["offline: literature unavailable"],
        )

    def view(self, run_id: str) -> Any:
        if run_id == "missing":
            raise NotFoundError("workforce_run", run_id)
        return SimpleNamespace(
            run_id=run_id,
            state="completed",
            nodes=[],
            critique=None,
            synthesis=None,
            limitations=[],
        )


class StubHarness:
    def __init__(self) -> None:
        self.decisions: list[tuple[str, str, str, str]] = []
        self.queue: dict[str, Any] = {"count": 0, "items": []}

    def approvals(self) -> dict[str, Any]:
        return self.queue

    def approve(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any:
        self.decisions.append(("approve", f"{run_id}:{step_key}", actor, rationale))
        return SimpleNamespace(run_id=run_id, state="executing")

    def reject(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any:
        self.decisions.append(("reject", f"{run_id}:{step_key}", actor, rationale))
        return SimpleNamespace(run_id=run_id, state="cancelled")

    def runs(self, limit: int = 10) -> list[Any]:
        return []


def _shell(**kwargs: Any) -> tuple[Shell, StubOrchestrator, StubHarness]:
    orchestrator, harness = StubOrchestrator(), StubHarness()
    console = Console(file=StringIO(), width=110, force_terminal=False)
    shell = Shell(orchestrator, harness, console, **kwargs)
    return shell, orchestrator, harness


def _text(renderables: list[Any]) -> str:
    buffer = StringIO()
    console = Console(file=buffer, width=110, record=True, force_terminal=False)
    for renderable in renderables:
        console.print(renderable)
    return buffer.getvalue()


def test_help_lists_the_execution_rule() -> None:
    shell, _, _ = _shell()
    out = _text(shell.dispatch("/help").renderables)
    assert "/run" in out and "approver" in out
    assert "/approvals" in out and "/quit" in out


def test_plain_english_only_plans_and_never_executes() -> None:
    shell, orchestrator, _ = _shell()
    reply = shell.dispatch("Which variants deserve the next assay?")
    out = _text(reply.renderables)
    assert orchestrator.plan_calls[0]["objective"] == "Which variants deserve the next assay?"
    assert orchestrator.run_calls == []
    assert "nothing has run" in out
    assert shell.pending is not None


def test_run_refuses_without_a_named_approver() -> None:
    shell, orchestrator, _ = _shell()
    shell.dispatch("Plan me something")
    reply = shell.dispatch("/run")
    assert reply.needs_actor == "/run"
    assert orchestrator.run_calls == [], "an unnamed run must not execute anything"


def test_run_records_the_approver_it_was_given() -> None:
    shell, orchestrator, _ = _shell()
    shell.dispatch("Plan me something")
    reply = shell.dispatch('/run --approver "ada lovelace"')
    assert orchestrator.run_calls[0]["approval"] == "ada lovelace"
    assert reply.last_run_id == "wf-ran"
    out = _text(reply.renderables)
    assert "completed" in out
    assert "a synthesis is a hypothesis" in out
    assert shell.pending is None, "a consumed plan must not be re-runnable by accident"


def test_an_error_is_a_hint_not_a_traceback() -> None:
    shell, _, _ = _shell()
    out = _text(shell.dispatch("/status missing").renderables)
    assert "Error: workforce_run not found" in out
    assert "Hint:" in out
    assert "Traceback" not in out


def test_unknown_commands_point_at_help() -> None:
    shell, _, _ = _shell()
    out = _text(shell.dispatch("/nope").renderables)
    assert "unknown command /nope" in out
    assert "/help" in out


def test_approvals_stay_human_decisions() -> None:
    shell, _, harness = _shell()
    harness.queue = {
        "count": 1,
        "items": [{"run_id": "abcdef123", "step_key": "apply", "tool": "evidence.apply_claim"}],
    }
    queue = _text(shell.dispatch("/approvals").renderables)
    assert "Approvals (1)" in queue
    assert "/approve abcdef123 apply" in queue

    reply = shell.dispatch("/approve abcdef123 apply")
    assert reply.needs_actor, "approve must ask for a name before deciding"
    assert harness.decisions == []

    shell.dispatch("/approve abcdef123 apply --actor test-operator --rationale 'checked the span'")
    assert harness.decisions == [
        ("approve", "abcdef123:apply", "test-operator", "checked the span")
    ]


def test_context_reaches_the_plan_so_specialists_are_not_skipped() -> None:
    shell, orchestrator, _ = _shell()
    shell.dispatch("/context protein P0A1B2")
    shell.dispatch("Is this protein a PETase?")
    assert orchestrator.plan_calls[0]["protein"] == "P0A1B2"
    assert "protein=P0A1B2" in _text(shell.dispatch("/context").renderables)


def test_quit_stops_the_loop() -> None:
    shell, _, _ = _shell()
    assert shell.dispatch("/quit").stop is True
    assert shell.dispatch("   ").renderables == []


def test_history_skips_clear_and_survives_a_missing_directory(tmp_path) -> None:
    path = tmp_path / "nested" / "history.txt"
    history = History(path)
    history.add("/clear")
    history.add("  ")
    history.add("hello")
    assert History(path).lines == ["hello"]


def test_each_turn_is_isolated_from_a_crash() -> None:
    class Exploding(StubOrchestrator):
        def plan(self, objective: str, **kwargs: Any) -> Any:
            raise RuntimeError("kaboom")

    shell = Shell(Exploding(), StubHarness(), Console(file=StringIO()))
    out = _text(shell.dispatch("plan this").renderables)
    assert "kaboom" in out and "nothing was changed" in out
    assert _text(shell.dispatch("/help").renderables).count("/run") >= 1


def test_without_a_terminal_the_shell_says_how_to_use_it(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    from enzyme_x.config import reset_settings_cache

    reset_settings_cache()
    try:
        result = CliRunner().invoke(cli_app, ["chat"], catch_exceptions=False)
        assert result.exit_code == 3
        assert "interactive terminal" in result.output
        assert "--objective" in result.output
    finally:
        reset_settings_cache()


def test_one_shot_mode_plans_without_a_terminal(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    from enzyme_x.config import get_settings, reset_settings_cache
    from enzyme_x.database.models import Base
    from enzyme_x.database.session import create_engine_and_sessionmaker

    reset_settings_cache()
    try:
        engine, _ = create_engine_and_sessionmaker(get_settings())
        Base.metadata.create_all(engine)
        result = CliRunner().invoke(
            cli_app, ["chat", "--objective", "Map the evidence for PETase kinetics"]
        )
        assert result.exit_code == 0, result.output
        assert "plan only" in result.output
        assert "add --approver" in result.output
    finally:
        reset_settings_cache()
