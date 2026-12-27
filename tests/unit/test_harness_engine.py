"""Step machine + deterministic engine semantics (fake tools, no science)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import Field

from enzyme_x.harness.checkpoint import MemoryCheckpointStore
from enzyme_x.harness.contracts import (
    HarnessBudget,
    HarnessEngine,
    HarnessPlan,
    HarnessRunOptions,
    HarnessRunState,
    HarnessStepSpec,
    StepExecution,
    StepStatus,
    ToolRisk,
)
from enzyme_x.harness.engine import DeterministicEngine, HarnessRunContext, StepMachine
from enzyme_x.harness.errors import HarnessBudgetExceeded
from enzyme_x.harness.planner import DeterministicPlanner, PlannerContext, plan_is_valid
from enzyme_x.harness.policy import BudgetTracker, HarnessPolicy
from enzyme_x.harness.tools import ArgsModel, ToolContext, ToolRegistry, ToolSpec


class _Args(ArgsModel):
    value: int = Field(default=1, ge=0, le=5)


def _build(calls: list[str]) -> ToolRegistry:
    registry = ToolRegistry(HarnessPolicy())

    def _read(args, ctx):  # type: ignore[no-untyped-def]
        calls.append("read")
        return {"value": args.value}

    def _stage(args, ctx):  # type: ignore[no-untyped-def]
        calls.append("stage")
        return {"staged": True}

    def _fail(args, ctx):  # type: ignore[no-untyped-def]
        calls.append("fail")
        raise RuntimeError("service unavailable")

    def _gov(args, ctx):  # type: ignore[no-untyped-def]
        calls.append("gov")
        return {"applied": True}

    registry.register(
        ToolSpec("read.value", "read", ToolRisk.READ_ONLY, _Args, "mock.read"),
        _read,
    )
    registry.register(
        ToolSpec("write.stage", "stage", ToolRisk.STAGED_WRITE, _Args, "mock.stage"),
        _stage,
    )
    registry.register(
        ToolSpec("read.fail", "fail", ToolRisk.READ_ONLY, _Args, "mock.fail"),
        _fail,
    )
    registry.register(
        ToolSpec("gov.apply", "gov", ToolRisk.GOVERNANCE_GATED, _Args, "mock.gov"),
        _gov,
    )
    return registry


def _ctx() -> ToolContext:
    return ToolContext(db=None, settings=None, session_id="sess", run_id="run")  # type: ignore[arg-type]


def _plan(steps: list[HarnessStepSpec]) -> HarnessPlan:
    return HarnessPlan(
        planner="test", planner_version="1", steps=steps, created_at=datetime.now(UTC)
    )


def _run_ctx(plan: HarnessPlan, *, budget: HarnessBudget | None = None, **kw) -> HarnessRunContext:
    policy = HarnessPolicy(budget=budget or HarnessBudget())
    return HarnessRunContext(
        run_id="run",
        session_id="sess",
        objective="test",
        tool_context=_ctx(),
        policy=policy,
        engine=HarnessEngine.DETERMINISTIC,
        plan=plan,
        checkpoint_store=MemoryCheckpointStore(),
        **kw,
    )


def test_deterministic_engine_runs_plan_and_checkpoints() -> None:
    calls: list[str] = []
    plan = _plan(
        [
            HarnessStepSpec(step_key="one", tool="read.value", arguments={"value": 2}),
            HarnessStepSpec(step_key="two", tool="write.stage"),
        ]
    )
    run = _run_ctx(plan)
    result = DeterministicEngine(_build(calls)).execute(run)
    assert result.state is HarnessRunState.COMPLETED
    assert [step.step_key for step in result.steps] == ["one", "two"]
    assert result.budget_usage.steps == 2
    assert result.budget_usage.tool_calls == 2
    assert calls == ["read", "stage"]
    history = run.checkpoint_store.history("run")  # type: ignore[union-attr]
    assert history and history[-1].completed_steps == ["one", "two"]


def test_optional_failure_yields_completed_with_limitations() -> None:
    calls: list[str] = []
    plan = _plan(
        [
            HarnessStepSpec(step_key="a", tool="read.value"),
            HarnessStepSpec(step_key="b", tool="read.fail", required=False, max_retries=0),
        ]
    )
    result = DeterministicEngine(_build(calls)).execute(_run_ctx(plan))
    assert result.state is HarnessRunState.COMPLETED_WITH_LIMITATIONS
    assert any("mode" not in item for item in result.limitations)
    assert any(step.status is StepStatus.FAILED for step in result.steps)


def test_required_failure_marks_run_failed() -> None:
    calls: list[str] = []
    plan = _plan([HarnessStepSpec(step_key="boom", tool="read.fail", max_retries=0)])
    result = DeterministicEngine(_build(calls)).execute(_run_ctx(plan))
    assert result.state is HarnessRunState.FAILED
    assert result.error == "failed:boom"


def test_retry_attempts_are_recorded_and_bounded() -> None:
    calls: list[str] = []
    plan = _plan([HarnessStepSpec(step_key="boom", tool="read.fail", max_retries=2)])
    result = DeterministicEngine(_build(calls)).execute(_run_ctx(plan))
    step = result.steps[0]
    assert step.attempts == 3
    assert calls.count("fail") == 3
    assert result.budget_usage.retries == 2


def test_budget_exhaustion_stops_the_run() -> None:
    calls: list[str] = []
    plan = _plan([HarnessStepSpec(step_key=f"s{i}", tool="read.value") for i in range(5)])
    result = DeterministicEngine(_build(calls)).execute(
        _run_ctx(plan, budget=HarnessBudget(max_steps=2))
    )
    assert result.state is HarnessRunState.BUDGET_EXHAUSTED
    assert len(result.steps) == 2


def test_approval_pause_then_resume() -> None:
    calls: list[str] = []
    plan = _plan(
        [
            HarnessStepSpec(step_key="read", tool="read.value"),
            HarnessStepSpec(step_key="apply", tool="gov.apply"),
        ]
    )
    run = _run_ctx(plan)
    registry = _build(calls)
    first = DeterministicEngine(registry).execute(run)
    assert first.state is HarnessRunState.AWAITING_APPROVAL
    assert first.pending_step == "apply"
    assert "gov" not in calls

    # A resumed run carries the persisted step history and the approval token.
    resumed = _run_ctx(plan, results=list(first.steps), approved_steps=frozenset({"apply"}))
    second = DeterministicEngine(registry).execute(resumed)
    assert second.state is HarnessRunState.COMPLETED
    assert calls == ["read", "gov"]
    assert [step.step_key for step in second.steps] == ["read", "apply"]


def test_machine_tracks_done_steps_and_pending() -> None:
    tracker = BudgetTracker(HarnessBudget())
    plan = _plan([HarnessStepSpec(step_key="x", tool="read.value")])
    machine = StepMachine(
        registry=_build([]),
        ctx=_ctx(),
        plan=plan,
        tracker=tracker,
        policy=HarnessPolicy(),
    )
    assert machine.pending_steps()[0].step_key == "x"
    machine.run_next()
    assert machine.done_steps == ["x"]
    assert machine.next_step() is None
    assert machine.state() is HarnessRunState.COMPLETED


def test_invalid_plan_is_rejected_without_running() -> None:
    plan = _plan([HarnessStepSpec(step_key="bad", tool="not.a.tool")])
    result = DeterministicEngine(_build([])).execute(_run_ctx(plan))
    assert result.state is HarnessRunState.FAILED
    assert "unknown tool" in (result.error or "")


def test_budget_tracker_reports_remaining() -> None:
    tracker = BudgetTracker(HarnessBudget(max_steps=3, max_tool_calls=4))
    tracker.note_step()
    tracker.note_tool_call(2)
    remaining = tracker.remaining()
    assert remaining["steps"] == 2
    assert remaining["tool_calls"] == 2
    assert tracker.check() == (True, None)


def test_plan_is_valid_detects_duplicates() -> None:
    calls: list[str] = []
    plan = _plan(
        [
            HarnessStepSpec(step_key="dup", tool="read.value"),
            HarnessStepSpec(step_key="dup", tool="read.value"),
        ]
    )
    valid, problems = plan_is_valid(plan, _build(calls))
    assert not valid
    assert any("duplicate" in problem for problem in problems)


def test_deterministic_planner_shape(egir_session, db) -> None:
    planner = DeterministicPlanner()
    plan = planner.plan(
        PlannerContext(
            db=db,
            session_id=egir_session.id,
            objective="audit",
            options=HarnessRunOptions(),
        )
    )
    keys = [step.step_key for step in plan.steps]
    assert keys[0] == "session_overview"
    assert "detect_gaps" in keys
    assert "plan_questions" in keys
    assert db is not None


def test_resumed_execution_skips_completed_steps() -> None:
    calls: list[str] = []
    plan = _plan(
        [
            HarnessStepSpec(step_key="a", tool="read.value"),
            HarnessStepSpec(step_key="b", tool="write.stage"),
        ]
    )
    completed = StepExecution(
        step_key="a",
        tool="read.value",
        status=StepStatus.COMPLETED,
        attempts=1,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )
    result = DeterministicEngine(_build(calls)).execute(_run_ctx(plan, results=[completed]))
    assert result.state is HarnessRunState.COMPLETED
    assert calls == ["stage"]


def test_budget_exceeded_error_type() -> None:
    with pytest.raises(HarnessBudgetExceeded):
        raise HarnessBudgetExceeded("limit", {"limit": "max_steps"})
