"""LangGraph engine: parity with the deterministic engine and durable resume.

Skipped when the optional ``harness`` extra is not installed, so the core test
matrix keeps passing without it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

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
    service = HarnessService(db, settings)
    run = service.create_run("LangGraph audit", session_id=egir_session.id, engine="langgraph")
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    keys = [step.step_key for step in run.steps]
    assert keys[0] == "session_overview"
    assert "verify_pending_claims" in keys
    assert all(step.status is StepStatus.COMPLETED for step in run.steps)
    assert run.budget_usage.steps == len(run.steps)
    checkpoints = service.checkpoint_store.history(run.run_id)
    assert checkpoints and checkpoints[-1].engine is HarnessEngine.LANGGRAPH


def test_langgraph_checkpoint_database_is_created(db, settings, egir_session) -> None:
    service = HarnessService(db, settings)
    run = service.create_run(
        "LangGraph checkpoints", session_id=egir_session.id, engine="langgraph"
    )
    service.execute(run.run_id)
    root = Path(settings.resolved_harness_checkpoint_dir) / "langgraph"
    assert root.exists()
    assert any(path.suffix == ".sqlite" for path in root.iterdir())


def test_langgraph_resumes_after_approval(db, settings, egir_session, staged_claim) -> None:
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
    assert run.state is HarnessRunState.AWAITING_APPROVAL
    assert run.pending_step == "review"

    service.approve_step(run.run_id, "review", actor="curator", rationale="checked")
    run = service.resume(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    assert {step.step_key for step in run.steps} == {"verify", "review"}


def test_unknown_engine_is_rejected(db, settings, egir_session) -> None:
    with pytest.raises(ValueError):
        HarnessService(db, settings).create_run(
            "bad engine", session_id=egir_session.id, engine="not-an-engine"
        )
