"""Operator views of the evaluation programme, and one controlled run endpoint.

Reads are cheap and safe: the suite manifest, stored runs, a run's report and the raw output of
any task (so a score can be audited from the outside). The single mutation is "run the suite
with a registered system": it accepts a system *name* from the registry, never a module path,
so an HTTP client cannot ask the server to import and execute arbitrary code.

The service gate is the same one every other mutation goes through — the API middleware
requires the ``researcher`` role for ``POST`` when keys are configured.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from enzyme_x.config import Settings, get_settings

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _settings_dep() -> Settings:
    return get_settings()


class RunRequest(BaseModel):
    """A run request. Only registered systems are reachable over HTTP."""

    system: str = Field(default="deterministic-baseline")
    task_ids: list[str] = Field(default_factory=list)
    repetitions: int = Field(default=1, ge=1, le=10)
    seed: int = 0


def _store(settings: Settings):  # type: ignore[no-untyped-def]
    from enzyme_x.evaluation.store import EvaluationStore

    return EvaluationStore(settings.evaluation_path)


def _loaded() -> Any:
    from enzyme_x.evaluation.suite import load_suite

    return load_suite(get_settings().evaluation_suite_file)


@router.get("")
def evaluation_overview(
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> dict:
    """Suite version, digest, coverage and whether comparisons are currently permitted."""

    loaded = _loaded()
    from enzyme_x.evaluation.suite import review_gate

    allowed, reasons = review_gate(loaded.suite)
    return {
        **loaded.manifest(),
        "comparisons_allowed": allowed,
        "comparison_blockers": reasons,
        "store": str(settings.evaluation_path),
        "default_system": settings.evaluation_default_system,
    }


@router.get("/runs")
def evaluation_runs(
    settings: Annotated[Settings, Depends(_settings_dep)],
    limit: int = Query(20, ge=1, le=200),
) -> dict:
    items = _store(settings).list_runs(limit=limit)
    return {"count": len(items), "items": items}


@router.get("/runs/{run_id}")
def evaluation_run(
    run_id: str,
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> dict:
    from enzyme_x.evaluation.report import report_json

    try:
        record = _store(settings).load(run_id)
    except Exception as exc:  # noqa: BLE001 - an absent run is a 404, not a stack trace
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found: {exc}") from exc
    return report_json(record)


@router.get("/runs/{run_id}/report", response_class=PlainTextResponse)
def evaluation_report(
    run_id: str,
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> str:
    from enzyme_x.evaluation.report import render_markdown

    store = _store(settings)
    try:
        record = store.load(run_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found: {exc}") from exc
    return store.report_text(run_id) or render_markdown(record)


@router.get("/runs/{run_id}/tasks/{task_id}")
def evaluation_raw_task(
    run_id: str,
    task_id: str,
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> dict:
    """The exact output a system produced for one task — the audit trail behind a score."""

    try:
        output = _store(settings).load_raw(run_id, task_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=f"no raw output: {exc}") from exc
    return output.model_dump(mode="json")


@router.post("/runs")
def evaluation_run_start(
    request: RunRequest,
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> dict:
    """Run the packaged suite with a registered system and store the result."""

    from enzyme_x.evaluation.report import render_markdown, report_json
    from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
    from enzyme_x.evaluation.systems import SYSTEM_BUILDERS, SystemNotAvailable, build_system

    if request.system not in SYSTEM_BUILDERS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"system {request.system!r} is not registered for remote runs; "
                f"choose from {sorted(SYSTEM_BUILDERS)}"
            ),
        )
    loaded = _loaded()
    total_cost = sum(task.budget.cost_usd for task in loaded.suite.tasks)
    total_compute = sum(task.budget.compute_minutes for task in loaded.suite.tasks)
    if total_cost > settings.evaluation_max_cost_usd + 1e-9:
        raise HTTPException(
            status_code=400,
            detail=(
                f"declared suite spend ${total_cost:.2f} exceeds the configured ceiling "
                f"${settings.evaluation_max_cost_usd:.2f}"
            ),
        )
    if total_compute > settings.evaluation_max_compute_minutes + 1e-9:
        raise HTTPException(
            status_code=400,
            detail=(
                f"declared suite compute {total_compute:.1f} min exceeds the configured ceiling "
                f"{settings.evaluation_max_compute_minutes:.1f}"
            ),
        )
    try:
        system = build_system(request.system)
    except SystemNotAvailable as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    runner = EvaluationRunner(loaded, workspace=settings.evaluation_path / "scratch")
    try:
        output = runner.execute(
            RunSpec(
                system=system,
                task_ids=request.task_ids or None,
                repetitions=request.repetitions,
                seed=request.seed,
            )
        )
    except Exception as exc:  # noqa: BLE001 - report a failed run, do not leak internals
        raise HTTPException(status_code=500, detail=f"evaluation run failed: {exc}") from exc
    report = render_markdown(output.record, suite_source=loaded.source)
    _store(settings).save(output.record, raw=output.raw, report=report)
    return report_json(output.record)


__all__ = ["router"]
