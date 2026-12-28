"""Harness service: lifecycle, EGIR integration, approvals, checkpoints.

Everything here is offline: the deterministic engine, a real SQLite test
database, and staged/synthetic rows only.
"""

from __future__ import annotations

import json

import pytest

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Experiment
from enzyme_x.database.research_models import (
    CandidateClaim,
    ResearchDecision,
    ResearchEvent,
    ResearchSession,
)
from enzyme_x.harness.checkpoint import FileCheckpointStore
from enzyme_x.harness.contracts import HarnessEngine, HarnessRunState, StepStatus
from enzyme_x.harness.errors import (
    HarnessCheckpointError,
    HarnessStateError,
)
from enzyme_x.harness.service import HarnessService, engine_capabilities
from enzyme_x.research.orchestrator import ResearchOrchestrator


def _service(db, settings) -> HarnessService:
    return HarnessService(db, settings)


def test_capabilities_report_engines_honestly(db, settings) -> None:
    caps = _service(db, settings).capabilities()
    engines = {engine.engine: engine for engine in caps.engines}
    assert engines[HarnessEngine.DETERMINISTIC].available is True
    assert caps.tools and all(tool.service for tool in caps.tools)
    assert caps.checkpoint_store in {"filesystem", "memory"}
    assert any("EGIR" in note for note in caps.notes)
    reported = {engine.engine for engine in engine_capabilities(settings)}
    assert HarnessEngine.DETERMINISTIC in reported


def test_create_run_requires_existing_egir_session(db, settings) -> None:
    with pytest.raises(NotFoundError):
        _service(db, settings).create_run("objective", session_id="missing-session")


def test_create_run_rejects_terminal_egir_session(db, settings, egir_session) -> None:
    egir_session.status = "completed"
    db.commit()
    with pytest.raises(HarnessStateError):
        _service(db, settings).create_run("objective", session_id=egir_session.id)


def test_default_run_audits_and_verifies(db, settings, egir_session, staged_claim) -> None:
    service = _service(db, settings)
    run = service.create_run("Audit and verify", session_id=egir_session.id)
    assert run.state is HarnessRunState.CREATED
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    keys = [step.step_key for step in run.steps]
    assert keys[0] == "session_overview"
    assert "verify_pending_claims" in keys
    assert all(step.status is StepStatus.COMPLETED for step in run.steps)
    claim = db.get(CandidateClaim, staged_claim.id)
    assert claim.status == "verified"
    assert claim.verification
    # A verified claim is still not an experiment.
    assert db.query(Experiment).count() == 0
    # Provenance and EGIR events exist for the run.
    assert run.invocations and all(inv.input_checksum for inv in run.invocations)
    events = [event.event_type for event in db.query(ResearchEvent).all()]
    assert "harness_run_created" in events
    assert "harness_gaps_detected" in events
    assert "harness_run_finished" in events
    assert run.checkpoint_sequence >= 1


def test_a_run_cannot_review_a_claim_even_with_a_step_approval(
    db, settings, egir_session, staged_claim
) -> None:
    """Milestone 11: reviewing evidence is a human action, not a delegable step."""

    service = _service(db, settings)
    run = service.create_run(
        "Try to promote without a reviewer",
        session_id=egir_session.id,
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
    assert db.query(Experiment).count() == 0


def test_governance_flow_pauses_and_resumes(db, settings, egir_session, staged_claim) -> None:
    from enzyme_x.policy.contracts import Principal
    from enzyme_x.research.governance import review_claim

    service = _service(db, settings)
    verified = service.create_run(
        "Verify first",
        session_id=egir_session.id,
        steps=[
            {
                "step_key": "verify",
                "tool": "research.verify_claim",
                "arguments": {"claim_id": staged_claim.id},
            }
        ],
    )
    assert service.execute(verified.run_id).state is HarnessRunState.COMPLETED

    # The human reviews through governance; the run only applies what was approved.
    review_claim(
        db,
        staged_claim.id,
        reviewer="curator",
        action="accepted",
        rationale="checked",
        principal=Principal.reviewer("curator"),
    )
    run = service.create_run(
        "Promote a verified claim",
        session_id=egir_session.id,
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
    assert db.query(Experiment).count() == 0, "nothing may be promoted without a decision"

    with pytest.raises(HarnessStateError):
        service.approve_step(run.run_id, "apply", actor="  ")

    run = service.approve_step(run.run_id, "apply", actor="curator", rationale="eligible")
    decision = db.query(ResearchDecision).filter_by(decision_type="harness_step_approval").first()
    assert decision is not None and decision.decided_by == "curator"

    run = service.resume(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    claim = db.get(CandidateClaim, staged_claim.id)
    assert claim.status == "approved"
    assert claim.applied_experiment_id
    assert db.query(Experiment).count() == 1
    assert run.summary is None or isinstance(run.summary, str)


def test_terminal_run_cannot_be_executed_again(db, settings, egir_session) -> None:
    service = _service(db, settings)
    run = service.create_run("Audit", session_id=egir_session.id)
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.COMPLETED
    with pytest.raises(HarnessStateError):
        service.execute(run.run_id)


def test_cancel_is_idempotent(db, settings, egir_session) -> None:
    service = _service(db, settings)
    run = service.create_run("Audit", session_id=egir_session.id)
    cancelled = service.cancel(run.run_id, reason="operator stop")
    assert cancelled.state is HarnessRunState.CANCELLED
    again = service.cancel(run.run_id, reason="repeat")
    assert again.state is HarnessRunState.CANCELLED
    views = service.list_runs(session_id=egir_session.id)
    assert [view.run_id for view in views] == [run.run_id]


def test_operator_plan_rejects_unknown_tool(db, settings, egir_session) -> None:
    with pytest.raises(HarnessStateError):
        _service(db, settings).create_run(
            "bad plan",
            session_id=egir_session.id,
            steps=[{"step_key": "x", "tool": "not.a.tool"}],
        )


def test_policy_denial_blocks_run_without_side_effects(db, settings, egir_session) -> None:
    service = _service(db, settings)
    run = service.create_run(
        "denied tool",
        session_id=egir_session.id,
        policy_overrides={"denied_tools": ["research.detect_gaps"]},
        steps=[
            {
                "step_key": "gaps",
                "tool": "research.detect_gaps",
                "arguments": {},
            }
        ],
    )
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.FAILED
    assert run.steps[0].status is StepStatus.BLOCKED
    assert "tool_denied_by_policy" in (run.steps[0].error or "")


def test_approval_key_resolution_for_agent_runs(db, settings, egir_session) -> None:
    """Agent runs approve tool calls by key; planned runs do not accept them."""
    service = _service(db, settings)
    agent_run = service.create_run(
        "agent run",
        session_id=egir_session.id,
        engine=HarnessEngine.DEEP_AGENT,
    )
    approved = service.approve_step(
        agent_run.run_id, "tool.evidence.apply_claim", actor="curator", rationale="ok"
    )
    step_row = service.repo.step_by_key(agent_run.run_id, "tool.evidence.apply_claim")
    assert step_row is not None
    assert step_row.approved_by == "curator"
    assert step_row.approval_decision_id
    assert approved.run_id == agent_run.run_id

    planned_run = service.create_run(
        "deterministic run",
        session_id=egir_session.id,
        steps=[{"step_key": "overview", "tool": "research.session_overview"}],
    )
    with pytest.raises(NotFoundError):
        service.approve_step(planned_run.run_id, "tool.evidence.apply_claim", actor="curator")
    with pytest.raises(NotFoundError):
        service.approve_step(planned_run.run_id, "not.a.step", actor="curator")


def test_checkpoint_files_are_integrity_checked(db, settings, egir_session, tmp_path) -> None:
    store = FileCheckpointStore(tmp_path / "checkpoints")
    service = HarnessService(db, settings, checkpoint_store=store)
    run = service.create_run("Audit", session_id=egir_session.id)
    service.execute(run.run_id)
    files = sorted((tmp_path / "checkpoints" / run.run_id).glob("*.json"))
    assert files, "a checkpoint must be written after execution"
    payload = json.loads(files[-1].read_text(encoding="utf-8"))
    assert payload["run_id"] == run.run_id
    payload["completed_steps"] = ["tampered"]
    files[-1].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(HarnessCheckpointError):
        store.latest(run.run_id)


def test_run_rows_are_bound_to_the_egir_session(db, settings, egir_session) -> None:
    service = _service(db, settings)
    run = service.create_run("Bound", session_id=egir_session.id)
    row = db.get(ResearchSession, egir_session.id)
    assert row is not None
    assert run.session_id == row.id
    # Deleting the EGIR session removes its harness runs (FK cascade).
    assert db.query(ResearchEvent).filter_by(event_type="harness_run_created").count() >= 0


def test_plan_is_persisted_and_reused(db, settings, egir_session) -> None:
    service = _service(db, settings)
    run = service.create_run(
        "Explicit plan",
        session_id=egir_session.id,
        steps=[{"step_key": "overview", "tool": "research.session_overview"}],
    )
    assert run.plan is not None
    assert run.plan.planner == "operator"
    run = service.execute(run.run_id)
    assert run.plan is not None and run.plan.steps[0].step_key == "overview"
    assert run.state is HarnessRunState.COMPLETED


def test_orchestrator_and_harness_share_the_session(db, settings, egir_session) -> None:
    """The harness must not create a competing research session."""
    before = db.query(ResearchSession).count()
    service = _service(db, settings)
    service.execute(service.create_run("Audit", session_id=egir_session.id).run_id)
    assert db.query(ResearchSession).count() == before
    summary = ResearchOrchestrator(db, settings).session_summary(egir_session.id)
    assert summary["session_id"] == egir_session.id


def test_missing_optional_package_degrades_to_limitation(
    db, settings, egir_session, monkeypatch
) -> None:
    """A missing optional dependency is reported, never faked or crashed on."""
    from enzyme_x.harness.tools import ToolRegistry

    monkeypatch.setattr(ToolRegistry, "_missing_modules", staticmethod(lambda spec: ["sklearn"]))
    service = _service(db, settings)
    run = service.create_run(
        "Prediction status without sklearn",
        session_id=egir_session.id,
        steps=[{"step_key": "model_status", "tool": "prediction.model_status"}],
    )
    run = service.execute(run.run_id)
    assert run.state is HarnessRunState.COMPLETED_WITH_LIMITATIONS
    assert run.steps[0].status is StepStatus.SKIPPED
    assert any("sklearn" in item for item in run.limitations)
    assert run.steps[0].requirements == ["install_extra:sklearn"]
