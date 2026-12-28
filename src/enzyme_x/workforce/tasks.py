"""The persisted task DAG: dependencies, states, cancellation and resume.

The DAG is the durable record of a delegation. It is written before any worker runs and
updated after each transition, so a crash, a cancellation or a restart leaves a truthful
picture of which tasks completed, which were in flight and which never started. Resume is
therefore a read, not a guess: completed nodes are never re-run, and side effects are
guarded by :mod:`enzyme_x.workforce.idempotency` on top of that.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enzyme_x.workforce.contracts import TaskNode
from enzyme_x.workforce.semantics import StrictModel, TaskState, WorkforceError
from enzyme_x.workforce.storage import JsonDirectory


def _now() -> str:
    return datetime.now(UTC).isoformat()


_TERMINAL = {TaskState.COMPLETED, TaskState.FAILED, TaskState.SKIPPED, TaskState.CANCELLED}


class TaskDAG(StrictModel):
    """A directed acyclic graph of delegated tasks with persisted state."""

    run_id: str
    nodes: dict[str, TaskNode] = {}
    cancelled: bool = False
    cancel_reason: str | None = None
    created_at: str = ""

    def add(self, node: TaskNode) -> TaskNode:
        if node.task_id in self.nodes:
            raise WorkforceError(f"duplicate task id {node.task_id!r} in the DAG")
        self.nodes[node.task_id] = node
        self.created_at = self.created_at or _now()
        self.topological_order()  # validates acyclicity after every insert
        return node

    # -- structure --------------------------------------------------------
    def dependencies(self, task_id: str) -> list[str]:
        node = self.nodes.get(task_id)
        return list(node.depends_on) if node else []

    def topological_order(self) -> list[str]:
        state: dict[str, int] = {}
        order: list[str] = []

        def visit(task_id: str, trail: tuple[str, ...]) -> None:
            mark = state.get(task_id, 0)
            if mark == 2:
                return
            if mark == 1:
                cycle = " -> ".join((*trail, task_id))
                raise WorkforceError(f"task DAG contains a dependency cycle: {cycle}")
            state[task_id] = 1
            node = self.nodes.get(task_id)
            if node is None:
                raise WorkforceError(f"task {task_id!r} is referenced but not in the DAG")
            for dep in node.depends_on:
                visit(dep, (*trail, task_id))
            state[task_id] = 2
            order.append(task_id)

        for task_id in list(self.nodes):
            visit(task_id, ())
        return order

    def layers(self) -> list[list[str]]:
        depth: dict[str, int] = {}
        for task_id in self.topological_order():
            deps = self.dependencies(task_id)
            depth[task_id] = 1 + max((depth[dep] for dep in deps), default=-1)
        layers: dict[int, list[str]] = {}
        for task_id, level in depth.items():
            layers.setdefault(level, []).append(task_id)
        return [layers[level] for level in sorted(layers)]

    def ready(self) -> list[str]:
        """Pending tasks whose dependencies are all complete, in DAG order."""

        out: list[str] = []
        for task_id in self.topological_order():
            node = self.nodes[task_id]
            if node.state is not TaskState.PENDING:
                continue
            if all(
                self.nodes[dep].state is TaskState.COMPLETED
                for dep in node.depends_on
                if dep in self.nodes
            ):
                out.append(task_id)
        return out

    def unfinished(self) -> list[str]:
        return [task_id for task_id, node in self.nodes.items() if node.state not in _TERMINAL]

    def completed(self) -> list[str]:
        return [
            task_id for task_id, node in self.nodes.items() if node.state is TaskState.COMPLETED
        ]

    def in_flight(self) -> list[str]:
        return [
            task_id
            for task_id in self.unfinished()
            if self.nodes[task_id].state is not TaskState.PENDING
        ]

    # -- transitions ------------------------------------------------------
    def mark_ready(self, task_ids: Iterable[str] | None = None) -> None:
        targets = list(task_ids) if task_ids is not None else self.ready()
        for task_id in targets:
            node = self.nodes.get(task_id)
            if node is not None and node.state is TaskState.PENDING:
                node.state = TaskState.READY

    def mark_running(self, task_id: str, *, resumed_from: str | None = None) -> TaskNode:
        node = self.nodes[task_id]
        if self.cancelled:
            raise WorkforceError("the run is cancelled; no new work may start")
        node.state = TaskState.RUNNING
        node.attempts += 1
        node.started_at = _now()
        if resumed_from:
            node.resumed_from = resumed_from
        return node

    def mark_completed(
        self,
        task_id: str,
        *,
        execution_ids: list[str] | None = None,
        report_task_id: str | None = None,
    ) -> TaskNode:
        node = self.nodes[task_id]
        node.state = TaskState.COMPLETED
        node.finished_at = _now()
        node.execution_ids = list(execution_ids or [])
        node.report_task_id = report_task_id or task_id
        node.error = None
        return node

    def mark_failed(self, task_id: str, *, error: str) -> TaskNode:
        node = self.nodes[task_id]
        node.state = TaskState.FAILED
        node.finished_at = _now()
        node.error = error[:500]
        return node

    def mark_skipped(self, task_id: str, *, reason: str) -> TaskNode:
        node = self.nodes[task_id]
        node.state = TaskState.SKIPPED
        node.finished_at = _now()
        node.skipped_reason = reason[:300]
        return node

    def cancel(self, *, reason: str = "") -> TaskDAG:
        """Cancel everything that has not started; leave the record of what ran intact."""

        self.cancelled = True
        self.cancel_reason = reason or "cancelled by operator"
        for node in self.nodes.values():
            if node.state in {TaskState.PENDING, TaskState.READY}:
                node.state = TaskState.CANCELLED
                node.finished_at = _now()
                node.skipped_reason = self.cancel_reason
        return self

    def resume(self) -> list[str]:
        """Return the work that still needs doing after a restart.

        Completed tasks are not returned, and tasks that were running are returned as
        pending again with ``resumed_from`` set by :meth:`mark_running` — their scientific
        writes are protected by the idempotency ledger, not by optimism.
        """

        self.cancelled = False
        self.cancel_reason = None
        for node in self.nodes.values():
            if node.state in {TaskState.READY, TaskState.RUNNING}:
                node.state = TaskState.PENDING
                node.resumed_from = node.started_at
        return [
            task_id
            for task_id in self.topological_order()
            if self.nodes[task_id].state is TaskState.PENDING
        ]

    # -- views ------------------------------------------------------------
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for node in self.nodes.values():
            out[node.state.value] = out.get(node.state.value, 0) + 1
        return out

    def complete(self) -> bool:
        return all(node.state in _TERMINAL for node in self.nodes.values())

    def to_list(self) -> list[TaskNode]:
        return [self.nodes[task_id] for task_id in self.topological_order()]


class TaskDAGStore:
    """Persists one DAG per run so a restart can read it back."""

    def __init__(self, root: Path | None = None) -> None:
        self._dir = JsonDirectory(Path(root)) if root is not None else None
        self._memory: dict[str, dict[str, Any]] = {}

    def _doc(self, run_id: str) -> Any:
        return None if self._dir is None else self._dir.document(f"dag-{run_id}", default={})

    def save(self, dag: TaskDAG) -> TaskDAG:
        payload = dag.model_dump(mode="json")
        doc = self._doc(dag.run_id)
        if doc is not None:
            doc.write(payload)
        else:
            self._memory[dag.run_id] = payload
        return dag

    def load(self, run_id: str) -> TaskDAG | None:
        doc = self._doc(run_id)
        raw: dict[str, Any] | None = None
        if doc is not None:
            raw = doc.read() or None
        else:
            raw = self._memory.get(run_id)
        if not raw:
            return None
        return TaskDAG.model_validate(raw)


__all__ = ["TaskDAG", "TaskDAGStore"]
