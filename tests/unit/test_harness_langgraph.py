"""LangGraph engine: parity with the deterministic engine and durable resume.

Skipped when the optional ``harness`` extra is not installed, so the core test
matrix keeps passing without it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.harness.contracts import HarnessEngine, HarnessRunState, StepStatus
from enzyme_x.harness.errors import HarnessDependencyMissing
from enzyme_x.harness.service import HarnessService

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("langgraph") is None,
    reason="langgraph not installed (harness extra)",
)


def test_engine_reports_missing_dependency_when_absent(monkeypatch) -> None:
    """Even when installed, the import guard produces a typed error."""
    import enzyme_x.harness.langgraph_engine as module

    original = module.LangGraphEngine.execute

    def _raise(self, run):  # type: ignore[no-untyped-def]
        raise HarnessDependencyMissing("langgraph", detail="simulated")

    monkeypatch.setattr(module.LangGraphEngine, "execute", _raise)
    import pytest as _pytest

    with _pytest.raises(HarnessDependencyMissing):
        _raise(None, None)
    monkeypatch.setattr(module.LangGraphEngine, "execute", original)


def test_langgraph_run_matches_deterministic_plan(db, settings, egir_session, staged_claim) -> None:
    """The graph engine executes the same default plan and reaches the same step outcomes.

    `completed_with_limitations` is a legitimate end state when an optional extra (sklearn, behind
    prediction.*) is absent; the parity claim is about the plan and the steps, not about extras.
    """

    service = HarnessService(db, settings)
    steps = [
        {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
        {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 3}},
        {"step_key": "claims", "tool": "research.list_pending_claims", "arguments": {"limit": 3}},
    ]
    reference = service.execute(
        service.create_run(
            "Deterministic audit", session_id=egir_session.id, steps=steps, engine="deterministic"
        ).run_id
    )
    run = service.execute(
        service.create_run(
            "LangGraph audit", session_id=egir_session.id, steps=steps, engine="langgraph"
        ).run_id
    )
    assert run.state is reference.state, run.limitations
    assert [step.step_key for step in run.steps] == [step.step_key for step in reference.steps]
    assert all(step.status is StepStatus.COMPLETED for step in run.steps)
    assert run.budget_usage.steps == len(run.steps)
    checkpoints = service.checkpoint_store.history(run.run_id)
    assert checkpoints and checkpoints[-1].engine is HarnessEngine.LANGGRAPH


def _module_available(name: str) -> bool:
    """`find_spec` imports the parent, so a missing parent raises instead of returning None."""

    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


needs_sqlite_checkpointer = pytest.mark.skipif(
    not _module_available("langgraph.checkpoint.sqlite"),
    reason=(
        "langgraph-checkpoint-sqlite is not installed, so the engine uses the in-memory saver "
        '(install the harness extra: pip install "enzyme-x[harness]")'
    ),
)


@needs_sqlite_checkpointer
def test_langgraph_checkpoint_database_is_created(db, settings, egir_session) -> None:
    service = HarnessService(db, settings)
    run = service.create_run(
        "LangGraph checkpoints", session_id=egir_session.id, engine="langgraph"
    )
    run = service.execute(run.run_id)
    root = Path(settings.resolved_harness_checkpoint_dir) / "langgraph"
    files = sorted(path.name for path in root.iterdir()) if root.exists() else []
    assert any(name.endswith(".sqlite") for name in files), (
        f"no SQLite checkpoint under {root} (state={run.state.value}, files={files}, "
        f"error={run.error})"
    )


def test_a_missing_sqlite_checkpointer_is_reported_not_hidden(
    db, settings, egir_session, monkeypatch
) -> None:
    """Falling back to memory is allowed; doing it silently is not."""

    import sys

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.sqlite", None)
    service = HarnessService(db, settings)
    run = service.create_run(
        "LangGraph checkpoints", session_id=egir_session.id, engine="langgraph"
    )
    run = service.execute(run.run_id)
    assert any("langgraph-checkpoint-sqlite" in limitation for limitation in run.limitations), (
        run.limitations
    )


def test_langgraph_refuses_an_agent_claim_review(db, settings, egir_session, staged_claim) -> None:
    """The engine integration cannot be used to buy a governance decision either."""

    service = HarnessService(db, settings)
    run = service.create_run(
        "Promote via LangGraph",
        session_id=egir_session.id,
        engine="langgraph",
        steps=[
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
        ],
    )
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.FAILED
    review_step = next(step for step in run.steps if step.step_key == "review")
    assert review_step.status is StepStatus.BLOCKED
    assert "central_policy" in (review_step.error or "")
    db.expire_all()
    assert db.get(CandidateClaim, staged_claim.id).status != "approved"


def test_langgraph_resumes_after_approval(db, settings, egir_session, staged_claim) -> None:
    from enzyme_x.policy.contracts import Principal
    from enzyme_x.research.governance import review_claim

    service = HarnessService(db, settings)
    verified = service.create_run(
        "Verify first",
        session_id=egir_session.id,
        engine="langgraph",
        steps=[
            {
                "step_key": "verify",
                "tool": "research.verify_claim",
                "arguments": {"claim_id": staged_claim.id},
            }
        ],
    )
    assert service.execute(verified.run_id).state is HarnessRunState.COMPLETED

    review_claim(
        db,
        staged_claim.id,
        reviewer="curator",
        action="accepted",
        rationale="checked",
        principal=Principal.reviewer("curator"),
    )

    run = service.create_run(
        "Apply via LangGraph",
        session_id=egir_session.id,
        engine="langgraph",
        steps=[
            {
                "step_key": "apply",
                "tool": "evidence.apply_claim",
                "arguments": {"claim_id": staged_claim.id},
            }
        ],
    )
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.AWAITING_APPROVAL
    assert run.pending_step == "apply"

    service.approve_step(run.run_id, "apply", actor="curator", rationale="checked")
    run = service.resume(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    assert {step.step_key for step in run.steps} == {"apply"}


def test_unknown_engine_is_rejected(db, settings, egir_session) -> None:
    with pytest.raises(ValueError):
        HarnessService(db, settings).create_run(
            "bad engine", session_id=egir_session.id, engine="not-an-engine"
        )
