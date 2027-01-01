"""The harness terminal board: honest frames, empty states that name the next command."""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from enzyme_x.harness.service import HarnessService
from enzyme_x.harness.tui import HarnessTui, TuiState

READ_ONLY_STEPS = [
    {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
    {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 3}},
]


def _board(session_factory, settings, **state):  # type: ignore[no-untyped-def]
    return HarnessTui(session_factory, settings, state=TuiState(**state))


def _render(board) -> str:  # type: ignore[no-untyped-def]
    buffer = StringIO()
    console = Console(file=buffer, width=132, record=True, force_terminal=False)
    console.print(board.render())
    return buffer.getvalue()


def test_an_empty_board_names_the_command_that_fills_it(session_factory, settings) -> None:
    text = _render(_board(session_factory, settings))
    assert "Enzyme-X" in text and "harness" in text
    assert "nothing to show yet" in text
    assert "enzyme-x harness demo" in text
    assert "nothing is waiting" in text
    # Readiness is stated, never implied, and every failing check carries an action. Which checks
    # fail depends on the extras installed, so assert on the shape, not on one machine's answer.
    assert "degraded" in text or "ready" in text
    if "degraded" in text:
        assert "Needs attention" in text
        assert "What to do" in text


def test_a_finished_run_is_shown_with_its_provenance(db, settings, egir_session) -> None:
    service = HarnessService(db, settings)
    run = service.create_run(
        "Audit the session offline", session_id=egir_session.id, steps=READ_ONLY_STEPS
    )
    service.execute(run.run_id)

    text = _render(_board(db_session_factory(db), settings))
    assert run.run_id[:8] in text
    assert "completed" in text
    assert "research.session_overview" in text
    assert "computational prediction" in text or "unclassified" in text
    assert "resumable" in text and "no" in text
    assert "not a scientific result" in text
    assert "harness_run_finished" in text


def test_the_board_never_prints_a_fabricated_token_count(db, settings, egir_session) -> None:
    service = HarnessService(db, settings)
    service.create_run("Check the plan", session_id=egir_session.id, steps=READ_ONLY_STEPS)
    text = _render(_board(db_session_factory(db), settings))
    assert "tokens" not in text.lower()
    assert "cost" not in text.lower()


def test_a_gated_step_shows_the_exact_decision_command(
    db, settings, egir_session, staged_claim
) -> None:
    service = HarnessService(db, settings)
    run = service.create_run(
        "Promote a claim",
        session_id=egir_session.id,
        steps=[
            {
                "step_key": "apply",
                "tool": "evidence.apply_claim",
                "arguments": {"claim_id": staged_claim.id},
            }
        ],
    )
    service.execute(run.run_id)

    text = _render(_board(db_session_factory(db), settings))
    assert "Approvals (1)" in text
    assert "governance_gated" in text
    assert f"enzyme-x harness approve {run.run_id} apply --actor <your-name>" in text
    assert "enzyme-x harness reject" in text


def test_an_unreadable_run_is_a_stated_error_not_a_traceback(db, settings) -> None:
    text = _render(_board(db_session_factory(db), settings, run_id="nope"))
    assert "could not be read" in text


def test_the_board_reads_its_own_session_each_frame(db, settings, egir_session) -> None:
    board = _board(db_session_factory(db), settings)
    assert "nothing to show yet" in _render(board)

    service = HarnessService(db, settings)
    service.create_run("Second look", session_id=egir_session.id, steps=READ_ONLY_STEPS)
    db.commit()

    text = _render(board)
    assert "Second look" in text


def db_session_factory(db):  # type: ignore[no-untyped-def]
    """A factory that hands out the test session without closing it."""

    class _Factory:
        def __call__(self):  # noqa: ANN204 - context manager protocol
            return _open(db)

    return _Factory()


class _open:  # noqa: N801 - mimics a context manager from Session
    def __init__(self, session):  # type: ignore[no-untyped-def]
        self._session = session

    def __enter__(self):  # type: ignore[no-untyped-def]
        return self._session

    def __exit__(self, *exc: object) -> bool:
        return False


def test_the_headline_strip_counts_what_the_snapshot_actually_holds(
    db, settings, egir_session
) -> None:
    service = HarnessService(db, settings)
    run = service.create_run("Two steps", session_id=egir_session.id, steps=READ_ONLY_STEPS)
    service.execute(run.run_id)

    text = _render(_board(db_session_factory(db), settings))
    assert "steps" in text and "tool calls" in text
    assert "2/2" in text  # both planned steps completed
    assert "needs approval" in text and "checks" in text


def test_a_wide_terminal_puts_runs_and_approvals_side_by_side(db, settings) -> None:
    text = _render(_board(db_session_factory(db), settings, layout="wide"))
    paired = [line for line in text.splitlines() if "Runs" in line and "Approvals" in line]
    assert paired, "wide layout must share one row between runs and approvals"


def test_a_stacked_layout_keeps_them_on_separate_rows(db, settings) -> None:
    text = _render(_board(db_session_factory(db), settings, layout="stack"))
    assert not [line for line in text.splitlines() if "Runs" in line and "Approvals" in line]


def test_a_broken_query_becomes_a_named_section_not_a_traceback(settings) -> None:
    """A database without tables fails every query; the board must still render."""

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine("sqlite://")
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    text = _render(HarnessTui(factory, settings, state=TuiState()))
    assert "Sections that failed" in text
    assert "readiness" in text or "runs" in text
    assert "Traceback" not in text
    # Every failing section names a command that can fix or explain it.
    assert "enzyme-x doctor" in text


def test_relative_ages_are_human() -> None:
    from datetime import UTC, datetime, timedelta

    from enzyme_x.harness.tui import _ago

    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    assert _ago(now - timedelta(seconds=5), now=now) == "5 s ago"
    assert _ago(now - timedelta(minutes=7), now=now) == "7 m ago"
    assert _ago(now - timedelta(hours=5), now=now) == "5 h ago"
    assert _ago(now - timedelta(days=4), now=now) == "2026-12-25"
    assert _ago(None) == "—"


def test_the_footer_names_the_decision_command_and_the_dashboard(db, settings) -> None:
    text = _render(_board(db_session_factory(db), settings))
    assert "harness approve" in text
    assert "make frontend" in text
    assert "--once" in text
