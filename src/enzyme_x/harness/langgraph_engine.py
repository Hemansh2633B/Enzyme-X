"""Optional LangGraph engine: checkpointed graph over the shared step machine.

LangGraph supplies durable thread state and a graph runtime; it does **not**
get its own scientific state. Every node delegates to
:class:`enzyme_x.harness.engine.StepMachine`, so step semantics, policy gating
and provenance are identical to the deterministic engine.

The graph is:

``START → plan → execute → (execute | finalize) → END``

``plan`` reuses a persisted plan when one exists; ``execute`` runs exactly one
step per visit and stops on approval pauses, policy blocks or budget
exhaustion. A later invocation of the same thread continues where the machine
left off because completed steps are skipped.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Protocol, TypedDict

from enzyme_x.harness.checkpoint import CheckpointStore, build_checkpoint
from enzyme_x.harness.contracts import (
    BudgetUsage,
    HarnessEngine,
    HarnessExecutionResult,
    HarnessPlan,
    HarnessRunState,
    StepExecution,
    StepStatus,
)
from enzyme_x.harness.engine import (
    DeterministicEngine,
    HarnessRunContext,
    StepCallback,
    StepMachine,
    collapse_steps,
)
from enzyme_x.harness.errors import HarnessBudgetExceeded, HarnessDependencyMissing
from enzyme_x.harness.planner import Planner
from enzyme_x.harness.policy import BudgetTracker
from enzyme_x.harness.tools import ToolRegistry


class _GraphState(TypedDict, total=False):
    run_id: str
    resume: bool
    plan: dict[str, Any] | None
    results: list[dict[str, Any]]
    budget_usage: dict[str, Any]
    pending_step: str | None
    pending_reason: str | None
    halted_reason: str | None
    budget_exhausted: bool
    done: bool
    final_state: str


def _serialize_execution(execution: StepExecution) -> dict[str, Any]:
    return execution.model_dump(mode="json")


class LangGraphEngine:
    """Executes a harness run as a checkpointed LangGraph ``StateGraph``."""

    engine = HarnessEngine.LANGGRAPH

    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner | None = None,
        *,
        on_step: StepCallback | None = None,
    ) -> None:
        self.registry = registry
        self._deterministic = DeterministicEngine(registry, planner, on_step=on_step)
        self.on_step = on_step

    # -- public --------------------------------------------------------------
    def execute(self, run: HarnessRunContext) -> HarnessExecutionResult:
        try:
            from langgraph.graph import END, START, StateGraph  # noqa: F401
        except ModuleNotFoundError as exc:  # pragma: no cover - exercised by skip tests
            raise HarnessDependencyMissing(
                "langgraph", detail="install the 'harness' extra"
            ) from exc

        plan = self._deterministic.build_plan(run)
        tracker = BudgetTracker(run.budget, run.budget_usage)
        machine = StepMachine(
            registry=self.registry,
            ctx=run.tool_context,
            plan=plan,
            tracker=tracker,
            policy=run.policy,
            approved_steps=run.approved_steps,
            engine=HarnessEngine.LANGGRAPH,
            results=list(run.results),
        )
        budget_state = {"exhausted": False}

        # -- nodes -----------------------------------------------------------
        def node_plan(state: _GraphState) -> dict[str, Any]:
            existing = state.get("plan")
            if existing:
                loaded = HarnessPlan.model_validate(existing)
            else:
                loaded = plan
            return {"plan": loaded.model_dump(mode="json")}

        def node_execute(state: _GraphState) -> dict[str, Any]:
            try:
                execution = machine.run_next()
            except HarnessBudgetExceeded:
                budget_state["exhausted"] = True
                return {"budget_exhausted": True}
            if execution is None:
                return {"done": True}
            if self.on_step is not None:
                self.on_step(execution, tracker.snapshot())
            return {
                "results": [_serialize_execution(item) for item in machine.results],
                "budget_usage": tracker.snapshot().model_dump(mode="json"),
                "pending_step": machine.pending_step,
                "pending_reason": machine.pending_reason,
                "halted_reason": machine.halted_reason,
            }

        def node_finalize(state: _GraphState) -> dict[str, Any]:
            state_value = machine.state(budget_exhausted=budget_state["exhausted"])
            return {
                "final_state": state_value.value,
                "budget_usage": tracker.snapshot().model_dump(mode="json"),
                "pending_step": machine.pending_step,
            }

        def route(state: _GraphState) -> str:
            if state.get("done"):
                return "finalize"
            if machine.pending_step or machine.halted_reason:
                return "finalize"
            if budget_state["exhausted"]:
                return "finalize"
            if machine.next_step() is None:
                return "finalize"
            allowed, _reason = tracker.check()
            return "execute" if allowed else "finalize"

        graph = StateGraph(_GraphState)
        graph.add_node("plan", node_plan)
        graph.add_node("execute", node_execute)
        graph.add_node("finalize", node_finalize)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "execute")
        graph.add_conditional_edges(
            "execute", route, {"execute": "execute", "finalize": "finalize"}
        )
        graph.add_edge("finalize", END)

        durable = _checkpointer(run)
        with durable as checkpointer:
            compiled = graph.compile(checkpointer=checkpointer, name="enzyme_x_harness")
            config: Any = {
                "configurable": {"thread_id": run.thread_id or run.run_id},
                "recursion_limit": max(30, len(plan.steps) * 4),
            }
            prior = compiled.get_state(config)
            has_prior = bool(getattr(prior, "values", None))
            graph_input: _GraphState = {"resume": True} if has_prior else {"run_id": run.run_id}
            final = compiled.invoke(graph_input, config)

        state_value = HarnessRunState(
            final.get("final_state")
            or machine.state(budget_exhausted=budget_state["exhausted"]).value
        )
        usage = tracker.settle()
        _save_checkpoint(run, state_value, machine, usage)
        return HarnessExecutionResult(
            run_id=run.run_id,
            state=state_value,
            plan=plan,
            steps=collapse_steps(machine.results),
            budget_usage=usage,
            pending_step=machine.pending_step,
            pending_reason=machine.pending_reason,
            error=machine.halted_reason,
            engine=self.engine,
            summary=(
                "LangGraph engine completed the plan."
                if state_value is HarnessRunState.COMPLETED
                else None
            ),
            limitations=[
                *machine.limitations(),
                *_checkpoint_limitations(durable.store_kind),
            ],
        )


def _checkpoint_limitations(store_kind: str) -> list[str]:
    """Say out loud when a run cannot be resumed, instead of falling back silently."""

    if store_kind == "sqlite":
        return []
    return [
        "LangGraph checkpoints for this run are in memory only: "
        "langgraph-checkpoint-sqlite is not installed, so the run cannot be resumed after this "
        'process exits (install the harness extra: pip install "enzyme-x[harness]").',
    ]


class _checkpointer:  # noqa: N801 - context-manager helper
    """Context manager yielding a LangGraph checkpointer.

    Durable SQLite checkpoints are used when ``langgraph-checkpoint-sqlite`` is
    installed and the harness checkpoint directory is writable; otherwise the
    in-memory saver is used, which still gives within-process resume.
    """

    def __init__(self, run: HarnessRunContext) -> None:
        self.run = run
        self._connection: sqlite3.Connection | None = None
        self.store_kind = "memory"

    def __enter__(self) -> Any:
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver

            root: Path | None = None
            store = self.run.checkpoint_store
            store_root = getattr(store, "root", None) if store is not None else None
            if store_root is not None:
                root = Path(store_root) / "langgraph"
            if root is not None:
                root.mkdir(parents=True, exist_ok=True)
                db_path = root / f"{self.run.run_id}.sqlite"
                self._connection = sqlite3.connect(db_path, check_same_thread=False)
                self.store_kind = "sqlite"
                return SqliteSaver(self._connection)
        except (ModuleNotFoundError, ImportError, sqlite3.Error):
            pass
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()

    def __exit__(self, *_exc: Any) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None


class StepSource(Protocol):
    """Anything exposing executed steps for checkpointing."""

    results: list[StepExecution]

    @property
    def pending_step(self) -> str | None: ...

    @property
    def halted_reason(self) -> str | None: ...


def _save_checkpoint(
    run: HarnessRunContext,
    state: HarnessRunState,
    machine: StepSource,
    usage: BudgetUsage,
    *,
    pending_step: str | None = None,
) -> None:
    store: CheckpointStore | None = run.checkpoint_store
    if store is None:
        return
    store.save(
        build_checkpoint(
            run_id=run.run_id,
            sequence=run.checkpoint_sequence + 1,
            engine=HarnessEngine.LANGGRAPH,
            state=state,
            step_index=len(machine.results),
            completed_steps=sorted({execution.step_key for execution in machine.results}),
            budget_usage=usage,
            pending_step=pending_step or machine.pending_step,
            engine_state={"engine": "langgraph", "halted_reason": machine.halted_reason},
        )
    )


def step_statuses(result: HarnessExecutionResult) -> list[StepStatus]:
    return [step.status for step in result.steps]
