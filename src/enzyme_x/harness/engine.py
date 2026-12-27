"""Step machine + deterministic execution engine.

``StepMachine`` is the single implementation of "run the next planned step":
policy gate → tool invocation → provenance → budget accounting → status. The
deterministic engine loops it; the LangGraph engine (an optional extra) wraps
the same machine in a checkpointed graph, so both engines have identical
scientific semantics and differ only in orchestration.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from enzyme_x.harness.checkpoint import CheckpointStore, build_checkpoint
from enzyme_x.harness.contracts import (
    BudgetUsage,
    GateDecision,
    HarnessBudget,
    HarnessEngine,
    HarnessExecutionResult,
    HarnessPlan,
    HarnessRunOptions,
    HarnessRunState,
    HarnessStepSpec,
    StepExecution,
    StepStatus,
    ToolOutcome,
    ToolOutcomeStatus,
)
from enzyme_x.harness.errors import HarnessBudgetExceeded
from enzyme_x.harness.planner import (
    DeterministicPlanner,
    Planner,
    PlannerContext,
    plan_is_valid,
)
from enzyme_x.harness.policy import BudgetTracker, HarnessPolicy
from enzyme_x.harness.serialization import bounded_text, sanitize_payload, to_jsonable
from enzyme_x.harness.tools import ToolContext, ToolRegistry

NON_RETRYABLE_ERROR_CLASSES = frozenset(
    {
        "HarnessPolicyViolation",
        "HarnessApprovalRequired",
        "HarnessDependencyMissing",
        "HarnessToolInputInvalid",
        "HarnessToolNotFound",
        "NotFoundError",
        "DataValidationError",
    }
)

_OUTCOME_STATUS = {
    ToolOutcomeStatus.COMPLETED: StepStatus.COMPLETED,
    ToolOutcomeStatus.FAILED: StepStatus.FAILED,
    ToolOutcomeStatus.BLOCKED: StepStatus.BLOCKED,
    ToolOutcomeStatus.AWAITING_APPROVAL: StepStatus.AWAITING_APPROVAL,
    ToolOutcomeStatus.UNAVAILABLE: StepStatus.SKIPPED,
}


def _now() -> datetime:
    return datetime.now(UTC)


def collapse_steps(executions: list[StepExecution]) -> list[StepExecution]:
    """Collapse repeated attempts of a step into its latest execution.

    The database stores one row per ``(run, step_key)``; the engine result
    mirrors that so callers see the current status of each plan step while the
    full attempt history remains available through invoked-tool provenance.
    """
    ordered: list[str] = []
    latest: dict[str, StepExecution] = {}
    for execution in executions:
        if execution.step_key not in latest:
            ordered.append(execution.step_key)
        latest[execution.step_key] = execution
    return [latest[key] for key in ordered]


def summarize_output(output: dict[str, Any], *, limit: int = 4000) -> dict[str, Any]:
    """Compact a tool output for the step row (full output stays reproducible)."""
    summary: dict[str, Any] = {}
    for key, value in output.items():
        if isinstance(value, list):
            summary[key] = {"count": len(value), "sample": value[:3]}
        elif isinstance(value, dict) and len(str(value)) > limit:
            summary[key] = {"keys": sorted(str(k) for k in value)[:20], "truncated": True}
        else:
            summary[key] = value
    return to_jsonable(sanitize_payload(summary))


@dataclass
class StepMachine:
    """Executes plan steps one at a time with policy, budget and provenance."""

    registry: ToolRegistry
    ctx: ToolContext
    plan: HarnessPlan
    tracker: BudgetTracker
    policy: HarnessPolicy
    approved_steps: frozenset[str] = frozenset()
    engine: HarnessEngine = HarnessEngine.DETERMINISTIC
    results: list[StepExecution] = field(default_factory=list)
    pending_step: str | None = None
    pending_reason: str | None = None
    halted_reason: str | None = None
    _done: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for execution in self.results:
            if execution.status in {
                StepStatus.COMPLETED,
                StepStatus.SKIPPED,
            } or (execution.status is StepStatus.FAILED and not self._retryable(execution)):
                self._done.add(execution.step_key)

    # -- planning ------------------------------------------------------------
    def pending_steps(self) -> list[HarnessStepSpec]:
        return [step for step in self.plan.steps if step.step_key not in self._done]

    def next_step(self) -> HarnessStepSpec | None:
        if self.pending_step or self.halted_reason:
            return None
        remaining = self.pending_steps()
        return remaining[0] if remaining else None

    # -- execution -----------------------------------------------------------
    def run_next(self) -> StepExecution | None:
        step = self.next_step()
        if step is None:
            return None
        allowed, reason = self.tracker.check()
        if not allowed:
            raise HarnessBudgetExceeded(
                f"run budget exhausted before step {step.step_key!r}: {reason}",
                {"run_id": self.ctx.run_id, "limit": reason},
            )
        max_retries = (
            step.max_retries
            if step.max_retries is not None
            else self.policy.budget.max_retries_per_step
        )
        attempts = 0
        execution: StepExecution | None = None
        while True:
            attempts += 1
            self.tracker.note_step()
            started = _now()
            outcome = self.registry.invoke(
                step.tool,
                step.arguments,
                self.ctx,
                step_key=step.step_key,
                approved_steps=self.approved_steps,
            )
            self.tracker.note_tool_call()
            execution = self._to_execution(step, outcome, attempts, started)
            if (
                execution.status is StepStatus.FAILED
                and attempts <= max_retries
                and self._retryable(execution)
            ):
                self.tracker.note_retry()
                continue
            break
        assert execution is not None  # loop always executes at least once
        self.results.append(execution)
        self._apply_outcome(step, execution)
        return execution

    def run_all(self) -> list[StepExecution]:
        while True:
            execution = self.run_next()
            if execution is None:
                break
            if execution.status in {
                StepStatus.AWAITING_APPROVAL,
                StepStatus.BLOCKED,
            }:
                break
        return self.results

    def _apply_outcome(self, step: HarnessStepSpec, execution: StepExecution) -> None:
        status = execution.status
        if status in {StepStatus.COMPLETED, StepStatus.SKIPPED}:
            self._done.add(step.step_key)
            return
        if status is StepStatus.AWAITING_APPROVAL:
            self.pending_step = step.step_key
            self.pending_reason = execution.error or "approval required"
            return
        if status is StepStatus.BLOCKED:
            self._done.add(step.step_key)
            if step.required:
                self.halted_reason = f"policy_blocked:{step.step_key}"
            return
        if status is StepStatus.FAILED:
            # Retries were already attempted inside ``run_next``; a failure that
            # reaches this point is final for this pass.
            self._done.add(step.step_key)
            if step.required:
                self.halted_reason = f"failed:{step.step_key}"
            return

    # -- status --------------------------------------------------------------
    def state(self, *, budget_exhausted: bool = False) -> HarnessRunState:
        if self.pending_step:
            return HarnessRunState.AWAITING_APPROVAL
        if budget_exhausted:
            return HarnessRunState.BUDGET_EXHAUSTED
        if self.halted_reason:
            return HarnessRunState.FAILED
        if self.pending_steps():
            return HarnessRunState.PAUSED
        degraded = [
            execution
            for execution in self.results
            if execution.status in {StepStatus.SKIPPED, StepStatus.FAILED}
        ]
        if degraded:
            return HarnessRunState.COMPLETED_WITH_LIMITATIONS
        return HarnessRunState.COMPLETED

    def limitations(self) -> list[str]:
        limitations: list[str] = []
        for execution in self.results:
            if execution.status is StepStatus.SKIPPED:
                limitations.append(
                    f"step {execution.step_key!r} skipped: {execution.error or 'unavailable'}"
                )
            elif execution.status is StepStatus.FAILED:
                limitations.append(
                    f"step {execution.step_key!r} failed: {execution.error or 'unknown error'}"
                )
            elif execution.status is StepStatus.BLOCKED:
                limitations.append(
                    f"step {execution.step_key!r} blocked by policy: {execution.error or 'denied'}"
                )
        if self.pending_step:
            limitations.append(f"step {self.pending_step!r} awaits an EGIR approval decision")
        return limitations

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _retryable(execution: StepExecution) -> bool:
        return (execution.error_class or "") not in NON_RETRYABLE_ERROR_CLASSES

    @property
    def done_steps(self) -> list[str]:
        return sorted(self._done)

    @staticmethod
    def _to_execution(
        step: HarnessStepSpec, outcome: ToolOutcome, attempts: int, started: datetime
    ) -> StepExecution:
        finished = _now()
        status = _OUTCOME_STATUS.get(outcome.status, StepStatus.FAILED)
        return StepExecution(
            step_key=step.step_key,
            tool=step.tool,
            status=status,
            attempts=attempts,
            output_summary=summarize_output(outcome.output or {}),
            error=bounded_text(outcome.error, 600) if outcome.error else None,
            error_class=outcome.error_class,
            requirements=list(outcome.requirements),
            provenance=outcome.provenance,
            gate=outcome.gate,
            started_at=started,
            finished_at=finished,
        )


@dataclass
class HarnessRunContext:
    """Everything an engine needs for one execution pass."""

    run_id: str
    session_id: str
    objective: str
    tool_context: ToolContext
    policy: HarnessPolicy
    options: HarnessRunOptions = field(default_factory=HarnessRunOptions)
    engine: HarnessEngine = HarnessEngine.DETERMINISTIC
    plan: HarnessPlan | None = None
    results: list[StepExecution] = field(default_factory=list)
    budget_usage: BudgetUsage = field(default_factory=BudgetUsage)
    approved_steps: frozenset[str] = frozenset()
    iteration_id: str | None = None
    thread_id: str | None = None
    checkpoint_sequence: int = 0
    checkpoint_store: CheckpointStore | None = None

    @property
    def budget(self) -> HarnessBudget:
        return self.policy.budget


StepCallback = Callable[[StepExecution, BudgetUsage], None]


class DeterministicEngine:
    """Core engine: no optional dependencies, resumable, policy-gated."""

    engine = HarnessEngine.DETERMINISTIC

    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner | None = None,
        *,
        on_step: StepCallback | None = None,
    ) -> None:
        self.registry = registry
        self.planner = planner or DeterministicPlanner()
        self.on_step = on_step

    def build_plan(self, run: HarnessRunContext) -> HarnessPlan:
        if run.plan is not None:
            return run.plan
        planner_ctx = PlannerContext(
            db=run.tool_context.db,
            session_id=run.session_id,
            objective=run.objective,
            options=run.options,
            iteration_id=run.iteration_id,
        )
        plan = self.planner.plan(planner_ctx)
        valid, problems = plan_is_valid(plan, self.registry)
        if not valid:
            return plan.model_copy(
                update={"rationale": plan.rationale + " INVALID PLAN: " + "; ".join(problems)}
            )
        return plan

    def execute(self, run: HarnessRunContext) -> HarnessExecutionResult:
        plan = self.build_plan(run)
        valid, problems = plan_is_valid(plan, self.registry)
        if not valid:
            return HarnessExecutionResult(
                run_id=run.run_id,
                state=HarnessRunState.FAILED,
                plan=plan,
                steps=list(run.results),
                budget_usage=run.budget_usage,
                error="invalid plan: " + "; ".join(problems),
                engine=self.engine,
            )
        tracker = BudgetTracker(run.budget, run.budget_usage)
        machine = StepMachine(
            registry=self.registry,
            ctx=run.tool_context,
            plan=plan,
            tracker=tracker,
            policy=run.policy,
            approved_steps=run.approved_steps,
            engine=self.engine,
            results=list(run.results),
        )
        budget_exhausted = False
        try:
            while True:
                execution = machine.run_next()
                if execution is None:
                    break
                if self.on_step is not None:
                    self.on_step(execution, tracker.snapshot())
                if execution.status in {
                    StepStatus.AWAITING_APPROVAL,
                    StepStatus.BLOCKED,
                }:
                    break
        except HarnessBudgetExceeded:
            budget_exhausted = True

        state = machine.state(budget_exhausted=budget_exhausted)
        usage = tracker.settle()
        if run.checkpoint_store is not None:
            run.checkpoint_store.save(
                build_checkpoint(
                    run_id=run.run_id,
                    sequence=run.checkpoint_sequence + 1,
                    engine=self.engine,
                    state=state,
                    step_index=len(machine.results),
                    completed_steps=sorted(machine._done),
                    budget_usage=usage,
                    pending_step=machine.pending_step,
                    engine_state={
                        "halted_reason": machine.halted_reason,
                        "budget_exhausted": budget_exhausted,
                    },
                )
            )
        return HarnessExecutionResult(
            run_id=run.run_id,
            state=state,
            plan=plan,
            steps=collapse_steps(machine.results),
            budget_usage=usage,
            pending_step=machine.pending_step,
            pending_reason=machine.pending_reason,
            error=machine.halted_reason,
            engine=self.engine,
            limitations=machine.limitations(),
        )


def outcome_requires_approval(outcome: ToolOutcome) -> bool:
    return outcome.gate is GateDecision.REQUIRE_APPROVAL
