"""Per-user and per-session compute budgets for agent submissions.

Budgets are enforced *before* anything reaches a scheduler and are computed from the
job records that already exist — this module keeps no ledger of its own. When a
submission is attached to a research session, the session's own budget (managed by
``IterationManager``) is checked as well; the two sets of violations are reported
together rather than one silently overriding the other.

Everything is stated in the units a human can argue with: jobs, concurrency, CPU
hours, GPU hours, wall-clock minutes, bytes.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.jobs import JobRecord
from enzyme_x.hpc.operations.estimates import GIB, ResourceEstimate
from enzyme_x.hpc.operations.workloads import BudgetDenied

ACTIVE_STATUSES = frozenset({"queued", "running", "unknown"})
GIB_FLOAT = float(GIB)


class HpcBudget(NormalizedModel):
    """Operator-configured ceilings for agent-submitted work."""

    max_jobs_per_window: int = 20
    window_hours: float = 24.0
    max_jobs_per_session: int = 10
    max_concurrent: int = 4
    max_cpu_hours: float = 96.0
    max_gpu_hours: float = 16.0
    max_walltime_minutes: int = 720
    max_storage_bytes: int = 200 * GIB
    enforce: bool = True

    @classmethod
    def from_settings(cls, settings: Any) -> HpcBudget:
        return cls(
            max_jobs_per_window=int(getattr(settings, "hpc_agent_max_jobs_per_window", 20)),
            window_hours=float(getattr(settings, "hpc_agent_window_hours", 24.0)),
            max_jobs_per_session=int(getattr(settings, "hpc_agent_max_jobs_per_session", 10)),
            max_concurrent=int(getattr(settings, "hpc_agent_max_concurrent", 4)),
            max_cpu_hours=float(getattr(settings, "hpc_agent_max_cpu_hours", 96.0)),
            max_gpu_hours=float(getattr(settings, "hpc_agent_max_gpu_hours", 16.0)),
            max_walltime_minutes=int(getattr(settings, "hpc_agent_max_walltime_minutes", 720)),
            max_storage_bytes=int(getattr(settings, "hpc_agent_max_storage_gb", 200)) * GIB,
            enforce=bool(getattr(settings, "hpc_agent_budget_enforced", True)),
        )

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class LedgerEntry(NormalizedModel):
    job_id: str
    status: str
    scheduler: str
    created_at: str | None = None
    session_id: str | None = None
    cpu_hours: float = 0.0
    gpu_hours: float = 0.0
    walltime_minutes: int = 0
    storage_bytes: int = 0


class Ledger(NormalizedModel):
    """What this deployment has already asked for, derived from job records."""

    window_hours: float
    n_jobs_all: int = 0
    n_jobs_in_window: int = 0
    n_active: int = 0
    n_session: int = 0
    cpu_hours: float = 0.0
    gpu_hours: float = 0.0
    storage_bytes: int = 0
    entries: list[LedgerEntry] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _entry_for(record: JobRecord) -> LedgerEntry:
    request = record.resource_request or (record.task_summary or {}).get("resources") or {}
    cpus = int(request.get("cpus") or 1)
    gpus = int(request.get("gpus") or 0)
    walltime = int(request.get("walltime_minutes") or 0)
    if not walltime and record.timeout_seconds:
        walltime = max(1, round(float(record.timeout_seconds) / 60.0))
    if not walltime and record.runtime_seconds:
        walltime = max(1, round(float(record.runtime_seconds) / 60.0))
    storage = 0
    workload = (record.task_summary or {}).get("m8") or {}
    if isinstance(workload, dict):
        storage = int((workload.get("estimate") or {}).get("storage_bytes") or 0)
    return LedgerEntry(
        job_id=record.job_id,
        status=record.status,
        scheduler=record.scheduler,
        created_at=record.created_at,
        session_id=record.session_id,
        cpu_hours=round(cpus * walltime / 60.0, 3),
        gpu_hours=round(gpus * walltime / 60.0, 3),
        walltime_minutes=walltime,
        storage_bytes=storage,
    )


def build_ledger(
    records: Iterable[JobRecord],
    *,
    window_hours: float,
    session_id: str | None = None,
    now: datetime | None = None,
) -> Ledger:
    """Summarise existing job records into the units the budget is expressed in."""
    reference = now or datetime.now(UTC)
    cutoff = reference - timedelta(hours=max(0.0, window_hours))
    ledger = Ledger(window_hours=window_hours)
    for record in records:
        ledger.n_jobs_all += 1
        entry = _entry_for(record)
        created = _parse_iso(entry.created_at)
        in_window = created is None or created >= cutoff
        if in_window:
            ledger.n_jobs_in_window += 1
            ledger.cpu_hours += entry.cpu_hours
            ledger.gpu_hours += entry.gpu_hours
            ledger.storage_bytes += entry.storage_bytes
        if record.status in ACTIVE_STATUSES:
            ledger.n_active += 1
        if session_id and entry.session_id == session_id:
            ledger.n_session += 1
        ledger.entries.append(entry)
    ledger.cpu_hours = round(ledger.cpu_hours, 3)
    ledger.gpu_hours = round(ledger.gpu_hours, 3)
    return ledger


def budget_violations(
    budget: HpcBudget,
    ledger: Ledger,
    estimate: ResourceEstimate,
    *,
    session_id: str | None = None,
    session_violations: Iterable[str] = (),
) -> list[str]:
    """Every cap this submission would break, with both sides of the comparison."""
    if not budget.enforce:
        return list(session_violations)
    cpu_hours = estimate.cpus * estimate.walltime_minutes / 60.0
    gpu_hours = estimate.gpus * estimate.walltime_minutes / 60.0
    storage_bytes = int(estimate.storage.bytes_estimate) if estimate.storage else 0
    violations: list[str] = []
    if ledger.n_jobs_in_window + 1 > budget.max_jobs_per_window:
        violations.append(
            f"job budget: {ledger.n_jobs_in_window} submitted in the last "
            f"{budget.window_hours:g}h + 1 planned > {budget.max_jobs_per_window}"
        )
    if ledger.n_active + 1 > budget.max_concurrent:
        violations.append(
            f"concurrency: {ledger.n_active} active + 1 planned > {budget.max_concurrent}"
        )
    if session_id and ledger.n_session + 1 > budget.max_jobs_per_session:
        violations.append(
            f"session budget: {ledger.n_session} job(s) for this session + 1 planned > "
            f"{budget.max_jobs_per_session}"
        )
    if ledger.cpu_hours + cpu_hours > budget.max_cpu_hours:
        violations.append(
            f"CPU-hour budget: {ledger.cpu_hours:.2f}h consumed + {cpu_hours:.2f}h planned > "
            f"{budget.max_cpu_hours:g}h"
        )
    if ledger.gpu_hours + gpu_hours > budget.max_gpu_hours:
        violations.append(
            f"GPU-hour budget: {ledger.gpu_hours:.2f}h consumed + {gpu_hours:.2f}h planned > "
            f"{budget.max_gpu_hours:g}h"
        )
    if estimate.walltime_minutes > budget.max_walltime_minutes:
        violations.append(
            f"wall clock: {estimate.walltime_minutes} min requested > "
            f"{budget.max_walltime_minutes} min allowed per job"
        )
    if ledger.storage_bytes + storage_bytes > budget.max_storage_bytes:
        violations.append(
            f"storage: {ledger.storage_bytes / GIB_FLOAT:.2f} GiB recorded + "
            f"{storage_bytes / GIB_FLOAT:.2f} GiB planned > "
            f"{budget.max_storage_bytes / GIB_FLOAT:.0f} GiB"
        )
    violations.extend(str(item) for item in session_violations)
    return violations


def enforce_budget(
    budget: HpcBudget,
    ledger: Ledger,
    estimate: ResourceEstimate,
    *,
    session_id: str | None = None,
    session_violations: Iterable[str] = (),
) -> None:
    violations = budget_violations(
        budget, ledger, estimate, session_id=session_id, session_violations=session_violations
    )
    if violations:
        raise BudgetDenied(
            "this submission would exceed the compute budget: "
            + "; ".join(violations)
            + ". Nothing was submitted; an operator can raise the cap and record why."
        )


def session_budget_check(
    session: Any, session_id: str | None, *, planned_tasks: int = 1
) -> dict[str, Any]:
    """Delegate to the research session's own budget, when there is one."""
    if session is None or not session_id:
        return {"allowed": True, "enforced": False, "violations": [], "consumed": {}}
    from enzyme_x.research.iterations import IterationManager

    manager = IterationManager(session)
    try:
        return dict(manager.check_budget(session_id, planned_tasks=planned_tasks))
    except Exception as exc:  # noqa: BLE001 - an unknown session must not allow work
        return {
            "allowed": False,
            "enforced": True,
            "violations": [f"session budget could not be evaluated: {exc}"],
            "consumed": {},
        }


def record_session_consumption(session: Any, session_id: str | None, jobs: int = 1) -> None:
    if session is None or not session_id:
        return
    from enzyme_x.research.iterations import IterationManager

    try:
        IterationManager(session).record_consumption(session_id, tasks=jobs)
    except Exception:  # noqa: BLE001 - consumption is best-effort bookkeeping
        return


__all__ = [
    "ACTIVE_STATUSES",
    "HpcBudget",
    "Ledger",
    "LedgerEntry",
    "budget_violations",
    "build_ledger",
    "enforce_budget",
    "record_session_consumption",
    "session_budget_check",
]
