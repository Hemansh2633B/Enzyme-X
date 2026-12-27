"""Harness service: run lifecycle, persistence and EGIR integration.

The service is the only place that turns an execution into database rows. It
refuses to create a run without an EGIR session, writes every state transition
to the EGIR event stream, and records approvals as EGIR ``research_decisions``
— the harness never grows a parallel governance store.
"""

from __future__ import annotations

import importlib.util
import uuid
from importlib import metadata
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import EvidenceType, ResearchSessionState
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import ResearchEvent
from enzyme_x.harness.checkpoint import FileCheckpointStore, MemoryCheckpointStore
from enzyme_x.harness.contracts import (
    TERMINAL_RUN_STATES,
    BudgetUsage,
    EngineCapability,
    HarnessBudget,
    HarnessCapabilities,
    HarnessEngine,
    HarnessExecutionResult,
    HarnessPlan,
    HarnessRunOptions,
    HarnessRunState,
    HarnessRunView,
    HarnessStepSpec,
    Provenance,
    StepExecution,
    StepStatus,
)
from enzyme_x.harness.engine import (
    DeterministicEngine,
    HarnessRunContext,
    StepCallback,
)
from enzyme_x.harness.errors import (
    HarnessDependencyMissing,
    HarnessError,
    HarnessNotConfigured,
    HarnessStateError,
)
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.harness.repository import HarnessRepository
from enzyme_x.harness.serialization import bounded_text, sanitize_payload, to_jsonable
from enzyme_x.harness.tools import ToolContext, ToolRegistry
from enzyme_x.harness.toolset import build_default_registry

TERMINAL_EGIR_STATES = {
    ResearchSessionState.COMPLETED.value,
    ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
    ResearchSessionState.FAILED.value,
    ResearchSessionState.CANCELLED.value,
}


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:  # pragma: no cover - environment dependent
        return None


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def engine_capabilities(settings: Settings | None = None) -> list[EngineCapability]:
    """Report engine availability honestly (never optimistically)."""
    effective = settings or get_settings()
    capabilities = [
        EngineCapability(
            engine=HarnessEngine.DETERMINISTIC,
            available=True,
            detail=(
                "Core engine (no optional dependencies). Resumable step execution "
                "with policy gating and provenance."
            ),
            packages={"enzyme-x": _package_version("enzyme-x")},
            requires=[],
        )
    ]
    langgraph_available = _installed("langgraph")
    capabilities.append(
        EngineCapability(
            engine=HarnessEngine.LANGGRAPH,
            available=langgraph_available,
            detail=(
                "LangGraph StateGraph with a checkpointer; identical step semantics "
                "to the deterministic engine."
                if langgraph_available
                else "not installed — install the 'harness' extra to enable it"
            ),
            packages={
                "langgraph": _package_version("langgraph"),
                "langgraph-checkpoint-sqlite": _package_version("langgraph-checkpoint-sqlite"),
            },
            requires=["harness"],
        )
    )
    deep_agents_available = _installed("deepagents")
    configured = bool(effective.harness_deep_agent_model)
    capabilities.append(
        EngineCapability(
            engine=HarnessEngine.DEEP_AGENT,
            available=deep_agents_available and configured,
            detail=(
                "Deep Agents adapter is installed and ENZYME_X_HARNESS_DEEP_AGENT_MODEL "
                "is configured."
                if deep_agents_available and configured
                else (
                    "not installed — install the 'deepagents' extra"
                    if not deep_agents_available
                    else "installed, but no model configured "
                    "(set ENZYME_X_HARNESS_DEEP_AGENT_MODEL=provider:model)"
                )
            ),
            packages={
                "deepagents": _package_version("deepagents"),
                "langchain-core": _package_version("langchain-core"),
            },
            requires=["harness"],
        )
    )
    return capabilities


class HarnessService:
    """Create, run, pause, approve and inspect harness runs."""

    def __init__(
        self,
        db: Session,
        settings: Settings | None = None,
        *,
        searcher: Any = None,
        checkpoint_store: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.repo = HarnessRepository(db)
        self.searcher = searcher
        self._checkpoint_store = checkpoint_store

    # -- introspection -------------------------------------------------------
    @property
    def checkpoint_store(self) -> Any:
        if self._checkpoint_store is not None:
            return self._checkpoint_store
        try:
            self._checkpoint_store = FileCheckpointStore(
                self.settings.resolved_harness_checkpoint_dir,
                max_records=self.settings.harness_max_checkpoints_per_run,
            )
        except OSError:  # pragma: no cover - read-only deployments
            self._checkpoint_store = MemoryCheckpointStore()
        return self._checkpoint_store

    def capabilities(self) -> HarnessCapabilities:
        policy = HarnessPolicy.from_settings(self.settings)
        registry = build_default_registry(policy)
        return HarnessCapabilities(
            engines=engine_capabilities(self.settings),
            tools=registry.descriptors(),
            checkpoint_store=getattr(self.checkpoint_store, "kind", "unknown"),
            mcp_available=_installed("mcp"),
            policy=policy.describe(),
            notes=[
                "Harness runs reference an existing EGIR session; they never create "
                "scientific state of their own.",
                "Approval-gated tools (governance, expensive compute) require an EGIR "
                "research decision before execution.",
                "LLM/agent engines are optional; the deterministic engine needs no "
                "model and no network.",
            ],
        )

    # -- lifecycle -----------------------------------------------------------
    def create_run(
        self,
        objective: str,
        *,
        session_id: str,
        engine: str | HarnessEngine = HarnessEngine.DETERMINISTIC,
        actor: str = "harness",
        options: dict[str, Any] | None = None,
        policy_overrides: dict[str, Any] | None = None,
        iteration_id: str | None = None,
        correlation_id: str | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> HarnessRunView:
        if not self.settings.harness_enabled:
            raise HarnessNotConfigured(
                "the execution harness is disabled (ENZYME_X_HARNESS_ENABLED=false)"
            )
        session_row = ResearchRepository(self.db).get_session(session_id)
        if session_row is None:
            raise NotFoundError("research_session", session_id)
        if session_row.status in TERMINAL_EGIR_STATES:
            raise HarnessStateError(
                "cannot start a harness run for a terminal EGIR session",
                {"session_id": session_id, "status": session_row.status},
            )
        engine_kind = engine if isinstance(engine, HarnessEngine) else HarnessEngine(engine)
        policy = HarnessPolicy.from_settings(self.settings, overrides=policy_overrides)
        run_options = HarnessRunOptions.model_validate(options or {})
        operator_plan = self._operator_plan(steps, policy) if steps else None
        run_id = str(uuid.uuid4())
        thread_id = f"harness-{run_id}"
        row = self.repo.create_run(
            session_id=session_id,
            objective=objective,
            engine=engine_kind,
            thread_id=thread_id,
            actor=actor,
            policy={
                "overrides": to_jsonable(policy_overrides or {}),
                "effective": policy.describe(),
            },
            budgets=policy.budget.model_dump(mode="json"),
            options=run_options.model_dump(mode="json"),
            iteration_id=iteration_id,
            correlation_id=correlation_id,
            checkpoint_store=getattr(self.checkpoint_store, "kind", "filesystem"),
        )
        row.id = run_id
        if operator_plan is not None:
            row.plan = operator_plan.model_dump(mode="json")
        self.db.add(
            ResearchEvent(
                session_id=session_id,
                event_type="harness_run_created",
                payload={
                    "run_id": run_id,
                    "engine": engine_kind.value,
                    "objective": bounded_text(objective, 400),
                    "actor": actor,
                },
            )
        )
        self.db.commit()
        return self.view(run_id)

    def execute(self, run_id: str) -> HarnessRunView:
        """Run (or resume) a harness run to its next stopping point."""
        row = self.repo.get_run(run_id)
        if HarnessRunState(row.state) in TERMINAL_RUN_STATES:
            raise HarnessStateError(
                "harness run is terminal and cannot be executed again",
                {"run_id": run_id, "state": row.state},
            )
        if HarnessRunState(row.state) is HarnessRunState.BUDGET_EXHAUSTED:
            raise HarnessStateError(
                "run budget is exhausted; start a new run with a larger budget",
                {"run_id": run_id, "state": row.state},
            )
        session_row = ResearchRepository(self.db).get_session(row.session_id)
        if session_row is None:
            raise NotFoundError("research_session", row.session_id)
        if session_row.status in TERMINAL_EGIR_STATES:
            raise HarnessStateError(
                "EGIR session is terminal; the harness will not mutate it",
                {"session_id": row.session_id, "status": session_row.status},
            )
        engine_kind = HarnessEngine(row.engine)
        policy = HarnessPolicy.from_settings(
            self.settings, overrides=(row.policy or {}).get("overrides") or {}
        )
        plan = self.repo.plan_of(row)
        results = self.repo.executions_for(run_id)
        approved = self.repo.approved_step_keys(run_id)
        budget_usage = BudgetUsage.model_validate(row.budget_usage or {})

        registry = build_default_registry(policy, on_invocation=self._invocation_sink(run_id))
        tool_ctx = ToolContext(
            db=self.db,
            settings=self.settings,
            session_id=row.session_id,
            run_id=run_id,
            iteration_id=row.iteration_id,
            actor=row.actor,
            engine=engine_kind.value,
            extras={"searcher": self.searcher} if self.searcher is not None else {},
        )
        run_ctx = HarnessRunContext(
            run_id=run_id,
            session_id=row.session_id,
            objective=row.objective,
            tool_context=tool_ctx,
            policy=policy,
            options=HarnessRunOptions.model_validate(row.options or {}),
            engine=engine_kind,
            plan=plan,
            results=results,
            budget_usage=budget_usage,
            approved_steps=approved,
            iteration_id=row.iteration_id,
            checkpoint_sequence=int(row.checkpoint_sequence or 0),
            checkpoint_store=self.checkpoint_store,
        )
        self._transition(
            row, HarnessRunState.PLANNING if plan is None else HarnessRunState.EXECUTING
        )
        engine_impl = self._engine(engine_kind, registry, self._step_callback(row.id, plan))
        try:
            result = engine_impl.execute(run_ctx)
        except (HarnessDependencyMissing, HarnessNotConfigured, HarnessError) as exc:
            row.state = HarnessRunState.FAILED.value
            row.error = bounded_text(exc, 600)
            row.finished_at = _utcnow()
            self.db.add(
                ResearchEvent(
                    session_id=row.session_id,
                    event_type="harness_run_failed",
                    payload={"run_id": run_id, "error": bounded_text(exc, 300)},
                )
            )
            self.db.commit()
            raise
        self._apply_result(row, result)
        self.db.commit()
        return self.view(run_id)

    def resume(self, run_id: str) -> HarnessRunView:
        return self.execute(run_id)

    def approve_step(
        self,
        run_id: str,
        step_key: str,
        *,
        actor: str,
        rationale: str = "",
    ) -> HarnessRunView:
        """Record an EGIR decision authorising one approval-gated step."""
        if not actor.strip():
            raise HarnessStateError(
                "an approval requires a named, accountable actor",
                {"run_id": run_id, "step_key": step_key},
            )
        row = self.repo.get_run(run_id)
        if HarnessRunState(row.state) in TERMINAL_RUN_STATES:
            raise HarnessStateError(
                "harness run is terminal; approvals are no longer accepted",
                {"run_id": run_id, "state": row.state},
            )
        plan = self.repo.plan_of(row)
        step_spec = _find_step(plan, step_key)
        if step_spec is None:
            step_spec = self._agent_step_spec(row, step_key)
        if step_spec is None:
            raise NotFoundError("harness_step", f"{run_id}/{step_key}")
        existing = self.repo.step_by_key(run_id, step_key)
        if existing is None:
            risk = self._tool_risk(step_spec.tool)
            self.repo.upsert_step(
                run_id,
                StepExecution(step_key=step_key, tool=step_spec.tool, status=StepStatus.PENDING),
                risk=risk.value if risk else None,
                arguments=step_spec.arguments,
                step_index=_step_index(plan, step_key),
            )
        from enzyme_x.research.governance import record_decision

        decision = record_decision(
            self.db,
            session_id=row.session_id,
            decision_type="harness_step_approval",
            actor=actor,
            rationale=rationale or f"approve {step_spec.tool} for harness step {step_key}",
            metadata={
                "run_id": run_id,
                "step_key": step_key,
                "tool": step_spec.tool,
                "risk": self._tool_risk(step_spec.tool).value
                if self._tool_risk(step_spec.tool)
                else None,
            },
        )
        self.repo.set_approval(
            run_id, step_key, decision_id=decision.id if decision else None, actor=actor
        )
        self.db.add(
            ResearchEvent(
                session_id=row.session_id,
                event_type="harness_step_approved",
                payload={
                    "run_id": run_id,
                    "step_key": step_key,
                    "actor": actor,
                    "decision_id": decision.id if decision else None,
                },
            )
        )
        self.db.commit()
        return self.view(run_id)

    def cancel(self, run_id: str, *, reason: str = "", actor: str = "harness") -> HarnessRunView:  # noqa: ARG002
        row = self.repo.get_run(run_id)
        if HarnessRunState(row.state) in TERMINAL_RUN_STATES:
            return self.view(run_id)
        row.state = HarnessRunState.CANCELLED.value
        row.finished_at = _utcnow()
        row.error = bounded_text(reason, 600) or "cancelled by operator"
        self.db.add(
            ResearchEvent(
                session_id=row.session_id,
                event_type="harness_run_cancelled",
                payload={"run_id": run_id, "reason": row.error},
            )
        )
        self.db.commit()
        return self.view(run_id)

    def list_runs(
        self, *, session_id: str | None = None, state: str | None = None, limit: int = 50
    ) -> list[HarnessRunView]:
        return [
            self.view(row.id)
            for row in self.repo.list_runs(session_id=session_id, state=state, limit=limit)
        ]

    def view(self, run_id: str) -> HarnessRunView:
        row = self.repo.get_run(run_id)
        steps = self.repo.executions_for(run_id)
        invocations = [
            Provenance(
                execution_id=inv.execution_id,
                run_id=run_id,
                session_id=row.session_id,
                step_key=inv.step_key,
                tool=inv.tool_name,
                tool_version=inv.tool_version,
                service=inv.service,
                service_version=inv.service_version,
                evidence_class=EvidenceType(inv.evidence_class or "unknown"),
                parameters=inv.parameters or {},
                input_checksum=inv.input_checksum or "",
                output_checksum=inv.output_checksum,
                started_at=inv.started_at or inv.created_at,
                finished_at=inv.finished_at or inv.created_at,
                duration_ms=int(inv.duration_ms or 0),
                artifacts=inv.artifacts or [],
                limitations=inv.limitations or [],
            )
            for inv in self.repo.invocations_for(run_id)
        ]
        return HarnessRunView(
            run_id=row.id,
            session_id=row.session_id,
            iteration_id=row.iteration_id,
            objective=row.objective,
            engine=HarnessEngine(row.engine),
            state=HarnessRunState(row.state),
            plan=self.repo.plan_of(row),
            budget=HarnessBudget.model_validate(row.budgets or {}),
            budget_usage=BudgetUsage.model_validate(row.budget_usage or {}),
            options=HarnessRunOptions.model_validate(row.options or {}),
            steps=steps,
            invocations=invocations,
            pending_step=row.pending_step,
            pending_reason=row.pending_reason,
            error=row.error,
            summary=row.summary,
            thread_id=row.thread_id,
            checkpoint_sequence=int(row.checkpoint_sequence or 0),
            created_at=row.created_at,
            started_at=row.started_at,
            finished_at=row.finished_at,
            limitations=list(row.limitations or []),
        )

    # -- internals -----------------------------------------------------------
    def _engine(
        self,
        engine: HarnessEngine,
        registry: ToolRegistry,
        on_step: StepCallback,
    ) -> Any:
        if engine is HarnessEngine.DETERMINISTIC:
            return DeterministicEngine(registry, on_step=on_step)
        if engine is HarnessEngine.LANGGRAPH:
            from enzyme_x.harness.langgraph_engine import LangGraphEngine

            return LangGraphEngine(registry, on_step=on_step)
        if engine is HarnessEngine.DEEP_AGENT:
            from enzyme_x.harness.deep_agent import DeepAgentEngine

            return DeepAgentEngine(settings=self.settings, registry=registry, on_step=on_step)
        raise HarnessNotConfigured(f"unknown harness engine: {engine!r}")

    def _transition(self, row: Any, state: HarnessRunState) -> None:
        previous = row.state
        row.state = state.value
        if row.started_at is None:
            row.started_at = _utcnow()
        self.db.add(
            ResearchEvent(
                session_id=row.session_id,
                event_type="harness_run_state_changed",
                state_from=previous,
                state_to=state.value,
                payload={"run_id": row.id},
            )
        )
        self.db.commit()

    def _step_callback(self, run_id: str, plan: HarnessPlan | None) -> StepCallback:
        def _persist(execution: StepExecution, usage: BudgetUsage) -> None:
            spec = _find_step(plan, execution.step_key) if plan else None
            self.repo.upsert_step(
                run_id,
                execution,
                risk=self._tool_risk(spec.tool).value
                if spec and self._tool_risk(spec.tool)
                else None,
                arguments=spec.arguments if spec else {},
                step_index=_step_index(plan, execution.step_key) if plan else 0,
            )
            row = self.repo.get_run(run_id)
            row.budget_usage = usage.model_dump(mode="json")
            self.db.commit()

        return _persist

    def _invocation_sink(self, run_id: str) -> Any:
        def _record(outcome: Any) -> None:
            if outcome.provenance is None:
                return
            step_row = (
                self.repo.step_by_key(run_id, outcome.provenance.step_key)
                if outcome.provenance.step_key
                else None
            )
            self.repo.record_invocation(
                run_id,
                outcome.provenance,
                step_id=step_row.id if step_row else None,
                status=outcome.status.value,
                gate=outcome.gate.value if outcome.gate else None,
                error=bounded_text(outcome.error, 600) if outcome.error else None,
                error_class=outcome.error_class,
            )
            self.db.flush()

        return _record

    def _operator_plan(self, steps: list[dict[str, Any]], policy: HarnessPolicy) -> HarnessPlan:
        """Validate an operator-supplied step list into a persisted plan."""
        from enzyme_x.harness.planner import plan_is_valid
        from enzyme_x.harness.toolset import build_default_registry as _registry

        specs = [HarnessStepSpec.model_validate(step) for step in steps]
        plan = HarnessPlan(
            planner="operator",
            planner_version="1.0.0",
            rationale="Explicit operator-supplied steps (validated against policy).",
            steps=specs,
            derived_from={"source": "operator"},
            created_at=_utcnow(),
        )
        registry = _registry(policy)
        valid, problems = plan_is_valid(plan, registry)
        if not valid:
            raise HarnessStateError(
                "invalid operator plan: " + "; ".join(problems), {"problems": problems}
            )
        return plan

    def _agent_step_spec(self, row: Any, step_key: str) -> HarnessStepSpec | None:
        """Resolve an agent tool-approval key (``tool.<name>``) to a step spec."""
        from enzyme_x.harness.deep_agent import tool_for_step_key

        if HarnessEngine(row.engine) is not HarnessEngine.DEEP_AGENT:
            return None
        tool_name = tool_for_step_key(step_key)
        if not tool_name:
            return None
        if self._tool_risk(tool_name) is None:
            return None
        return HarnessStepSpec(
            step_key=step_key,
            tool=tool_name,
            purpose="Approve one agent-requested tool call for this run.",
            required=False,
        )

    @staticmethod
    def _tool_risk(tool_name: str) -> Any:
        from enzyme_x.harness.toolset import tool_risk

        return tool_risk(tool_name)

    def _apply_result(self, row: Any, result: HarnessExecutionResult) -> None:
        if result.plan is not None:
            row.plan = result.plan.model_dump(mode="json")
        row.state = result.state.value
        row.budget_usage = result.budget_usage.model_dump(mode="json")
        row.pending_step = result.pending_step
        row.pending_reason = (
            bounded_text(result.pending_reason, 600) if result.pending_reason else None
        )
        row.error = bounded_text(result.error, 600) if result.error else None
        row.summary = bounded_text(result.summary, 8000) if result.summary else None
        row.limitations = to_jsonable(sanitize_payload(result.limitations))
        latest = self.checkpoint_store.latest(row.id)
        if latest is not None:
            row.checkpoint_sequence = latest.sequence
        if result.state in TERMINAL_RUN_STATES:
            row.finished_at = _utcnow()
        self.db.add(
            ResearchEvent(
                session_id=row.session_id,
                event_type="harness_run_finished"
                if result.state in TERMINAL_RUN_STATES
                else "harness_run_stopped",
                payload={
                    "run_id": row.id,
                    "state": result.state.value,
                    "pending_step": result.pending_step,
                    "steps": len(result.steps),
                    "limitations": result.limitations[:5],
                },
            )
        )


def _utcnow() -> Any:
    from datetime import UTC, datetime

    return datetime.now(UTC)


def _find_step(plan: HarnessPlan | None, step_key: str) -> HarnessStepSpec | None:
    if plan is None:
        return None
    for step in plan.steps:
        if step.step_key == step_key:
            return step
    return None


def _step_index(plan: HarnessPlan | None, step_key: str) -> int:
    if plan is None:
        return 0
    for index, step in enumerate(plan.steps):
        if step.step_key == step_key:
            return index
    return 0
