"""Per-iteration budgets: declared, charged and enforced.

Every iteration gets an explicit allowance for searches, tool calls, model tokens, money,
wall time and HPC jobs. The allowance is built from the operator's settings, may be
*lowered* per session, and may never be raised above the configured cap — a session that
wants a bigger budget changes the deployment setting, so there is one authoritative ceiling
rather than a per-run override nobody can audit.

Charging happens before the work: :meth:`BudgetTracker.charge` raises
:class:`BudgetRefusedError` when the next charge would exceed a limit, and the runner turns
that refusal into a ``budget_exhausted`` stop with the completed work kept intact.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from enzyme_x.workflow.contracts import BudgetUsage, IterationBudget
from enzyme_x.workflow.semantics import BudgetRefusedError, ProtectedConstraintError

#: Session-config keys an operator may use to lower this iteration's budget.
BUDGET_KEYS: tuple[str, ...] = (
    "searches",
    "tool_calls",
    "tokens",
    "cost_usd",
    "wall_time_seconds",
    "hpc_jobs",
)


def budget_from_settings(
    settings: Any,
    *,
    session_budgets: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    llm_enabled: bool = False,
) -> IterationBudget:
    """Build the allowance, refusing any override that would raise the configured cap."""

    cap = IterationBudget(
        searches=int(getattr(settings, "workflow_max_searches_per_iteration", 4)),
        tool_calls=int(getattr(settings, "workflow_max_tool_calls_per_iteration", 24)),
        tokens=int(getattr(settings, "workflow_max_tokens_per_iteration", 0)) if llm_enabled else 0,
        cost_usd=float(getattr(settings, "workflow_max_cost_usd_per_iteration", 0.0)),
        wall_time_seconds=int(getattr(settings, "workflow_max_wall_time_seconds", 900)),
        hpc_jobs=int(getattr(settings, "workflow_max_hpc_jobs_per_iteration", 0)),
    )
    values = cap.as_dict()

    session_budgets = dict(session_budgets or {})
    # EGIR already carries a per-iteration literature allowance; honour it when it is lower.
    literature_cap = session_budgets.get("max_searches_per_iteration")
    if isinstance(literature_cap, (int, float)):
        values["searches"] = min(values["searches"], float(literature_cap))

    requested = dict(overrides or {})
    unknown = sorted(set(requested) - set(BUDGET_KEYS))
    if unknown:
        raise ProtectedConstraintError(
            f"unknown budget dimension(s) {unknown}; budget keys are {list(BUDGET_KEYS)}"
        )
    for key, value in requested.items():
        try:
            amount = float(value)
        except (TypeError, ValueError) as exc:
            raise ProtectedConstraintError(f"budget {key} must be numeric, got {value!r}") from exc
        if amount < 0:
            raise ProtectedConstraintError(f"budget {key} cannot be negative")
        if amount > values[key]:
            raise ProtectedConstraintError(
                f"budget {key}={amount:g} would raise the configured cap "
                f"({values[key]:g}); raise the deployment setting instead"
            )
        values[key] = amount
    return IterationBudget(
        searches=int(values["searches"]),
        tool_calls=int(values["tool_calls"]),
        tokens=int(values["tokens"]),
        cost_usd=float(values["cost_usd"]),
        wall_time_seconds=int(values["wall_time_seconds"]),
        hpc_jobs=int(values["hpc_jobs"]),
    )


class BudgetTracker:
    """Charges an iteration's allowance and reports what is left.

    ``on_change`` receives the fresh usage so the caller can mirror it into EGIR (the
    ``research_budgets.consumed`` ledger) without this module knowing about the database.
    """

    def __init__(
        self,
        budget: IterationBudget,
        *,
        usage: BudgetUsage | None = None,
        on_change: Callable[[BudgetUsage], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        started_at: float | None = None,
    ) -> None:
        self.budget = budget
        self.usage = usage or BudgetUsage()
        self._on_change = on_change
        self._clock = clock
        self._started = clock() if started_at is None else started_at
        self._elapsed_charge = 0.0

    # -- charging ---------------------------------------------------------
    def charge(self, **delta: float) -> BudgetUsage:
        """Charge ``delta`` (e.g. ``searches=1``), refreshing wall time first."""

        self.tick()
        updated = self.usage.charge(self.budget, **delta)
        self.usage = updated
        if self._on_change is not None:
            self._on_change(self.usage)
        return self.usage

    def tick(self) -> BudgetUsage:
        """Charge the wall-clock time elapsed since the last tick."""

        elapsed = max(self._clock() - self._started - self._elapsed_charge, 0.0)
        if elapsed <= 0:
            return self.usage
        self._elapsed_charge += elapsed
        self.usage = BudgetUsage(
            **{
                **self.usage.as_dict(),
                "wall_time_seconds": self.usage.wall_time_seconds + elapsed,
            }
        )
        if self._on_change is not None:
            self._on_change(self.usage)
        return self.usage

    def require_time(self, seconds: float = 0.0) -> None:
        """Refuse up front when there is not enough wall time left for a step."""

        self.usage = self.usage.charge(self.budget, wall_time_seconds=seconds)

    # -- reporting --------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return self.usage.wall_time_seconds

    def remaining(self) -> dict[str, float]:
        limits = self.budget.as_dict()
        used = self.usage.as_dict()
        return {key: max(limit - used.get(key, 0.0), 0.0) for key, limit in limits.items()}

    def exhausted(self) -> list[str]:
        return self.usage.exhausted(self.budget)

    def exhausted_error(self) -> BudgetRefusedError:
        return BudgetRefusedError(
            "per-iteration budget exhausted: " + ", ".join(self.exhausted() or ["none"])
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "budget": self.budget.as_dict(),
            "usage": self.usage.as_dict(),
            "remaining": self.remaining(),
            "exhausted": self.exhausted(),
        }
