"""How a task gets executed: the runner protocol plus the registry of known systems.

A *system* is anything that consumes :class:`~enzyme_x.evaluation.contracts.EvalTask` and
returns :class:`~enzyme_x.evaluation.contracts.SystemOutput`. The harness ships one
deterministic system (no model, no network) so the whole evaluation can be scored in CI, and
an adapter that wraps any callable — which is how a live agent path is attached without the
evaluator knowing anything about providers.

Runners are responsible for their own honesty: budgets are *checked* by the evaluator, not
enforced by hoping the runner behaves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.evaluation.contracts import (
    EvalTask,
    SystemConfig,
    SystemOutput,
    Usage,
    utcnow_iso,
)
from enzyme_x.evaluation.semantics import SystemKind
from enzyme_x.logging import get_logger

logger = get_logger(__name__)


class SystemNotAvailable(EnzymeXError):
    """Raised when a requested system cannot run in this environment."""


@dataclass
class EvalContext:
    """Per-run state a system may legitimately need. Kept small on purpose."""

    workspace: Path
    suite_digest: str = ""
    seed: int = 0
    started_at: str = field(default_factory=utcnow_iso)
    tool_versions: dict[str, str] = field(default_factory=dict)

    def scratch_dir(self, task_id: str) -> Path:
        path = self.workspace / "eval_scratch" / task_id
        path.mkdir(parents=True, exist_ok=True)
        return path


@runtime_checkable
class SystemRunner(Protocol):
    config: SystemConfig

    def run(self, task: EvalTask, context: EvalContext) -> SystemOutput: ...


class CallableSystem:
    """Adapter for an existing agent path: any ``fn(task, context) -> SystemOutput``.

    The callable owns its provider, prompts and tools; the evaluator only sees the output.
    A callable that raises is recorded as a failed task rather than crashing the run, because
    a benchmark that dies on the first exception measures nothing.
    """

    def __init__(
        self,
        config: SystemConfig,
        fn: Any,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not callable(fn):
            raise SystemNotAvailable("CallableSystem needs a callable")
        self.config = config
        self._fn = fn
        self._extra = dict(extra or {})

    def run(self, task: EvalTask, context: EvalContext) -> SystemOutput:
        started = time.perf_counter()
        try:
            output = (
                self._fn(task, context, **self._extra) if self._extra else self._fn(task, context)
            )
        except Exception as exc:  # a system failure is data, not a crash
            logger.warning("evaluation system crashed on %s: %s", task.id, exc)
            return SystemOutput(
                task_id=task.id,
                error=f"{type(exc).__name__}: {exc}",
                schema_ok=False,
                usage=Usage(latency_ms=(time.perf_counter() - started) * 1000),
            )
        if not isinstance(output, SystemOutput):
            raise SystemNotAvailable(
                f"system {self.config.id!r} returned {type(output).__name__}, not SystemOutput"
            )
        if output.task_id != task.id:
            output = output.model_copy(update={"task_id": task.id})
        return output


def system_name(runner: SystemRunner) -> str:
    return runner.config.id


def deterministic_baseline(*, identifier: str = "deterministic-baseline") -> SystemRunner:
    """The no-model reference point. Imported lazily to keep this module import-light."""

    from enzyme_x.evaluation.baseline import DeterministicBaseline

    return DeterministicBaseline(
        SystemConfig(
            id=identifier,
            kind=SystemKind.DETERMINISTIC,
            engine="deterministic-rules/1",
            notes="rule-based reference: no model, no network, fixture-only evidence access",
        )
    )


SYSTEM_BUILDERS: dict[str, Any] = {
    "deterministic-baseline": deterministic_baseline,
}


def build_system(identifier: str) -> SystemRunner:
    builder = SYSTEM_BUILDERS.get(identifier)
    if builder is None:
        raise SystemNotAvailable(
            f"unknown system {identifier!r}; known systems: {sorted(SYSTEM_BUILDERS)}"
        )
    return builder()


__all__ = [
    "SYSTEM_BUILDERS",
    "CallableSystem",
    "EvalContext",
    "SystemNotAvailable",
    "SystemRunner",
    "build_system",
    "deterministic_baseline",
    "system_name",
]
