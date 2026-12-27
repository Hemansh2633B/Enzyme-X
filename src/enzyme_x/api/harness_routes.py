"""REST surface for the execution harness (Milestone H1).

Thin wrappers over :class:`enzyme_x.harness.service.HarnessService`: no science
lives here, and no endpoint can approve its own action — approvals name the
actor and are recorded as EGIR ``research_decisions``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from enzyme_x.api.dependencies import get_db, get_settings_dep
from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError, NotFoundError
from enzyme_x.harness.errors import (
    HarnessDependencyMissing,
    HarnessNotConfigured,
    HarnessPolicyViolation,
    HarnessStateError,
)

router = APIRouter(prefix="/harness", tags=["harness"])


def _service(db: Session, settings: Settings):  # type: ignore[no-untyped-def]
    from enzyme_x.harness.service import HarnessService

    return HarnessService(db, settings)


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, HarnessDependencyMissing):
        return HTTPException(status_code=501, detail=str(exc))
    if isinstance(exc, HarnessNotConfigured):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, HarnessStateError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, HarnessPolicyViolation):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, (EnzymeXError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


class HarnessRunCreateRequest(BaseModel):
    session_id: str = Field(min_length=1)
    objective: str = Field(min_length=3, max_length=4000)
    engine: str = "deterministic"
    actor: str = "api"
    options: dict[str, Any] = Field(default_factory=dict)
    policy_overrides: dict[str, Any] = Field(default_factory=dict)
    steps: list[dict[str, Any]] | None = None
    iteration_id: str | None = None


class HarnessApprovalRequest(BaseModel):
    actor: str = Field(min_length=1, max_length=100)
    rationale: str = Field(default="", max_length=2000)


class HarnessCancelRequest(BaseModel):
    reason: str = Field(default="", max_length=2000)


@router.get("/capabilities")
def harness_capabilities(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    return _service(db, settings).capabilities().model_dump(mode="json")


@router.get("/tools")
def harness_tools(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> list[dict[str, Any]]:
    return [
        descriptor.model_dump(mode="json")
        for descriptor in _service(db, settings).capabilities().tools
    ]


@router.post("/runs", status_code=201)
def harness_create_run(
    payload: HarnessRunCreateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        run = _service(db, settings).create_run(
            payload.objective,
            session_id=payload.session_id,
            engine=payload.engine,
            actor=payload.actor,
            options=payload.options,
            policy_overrides=payload.policy_overrides,
            iteration_id=payload.iteration_id,
            steps=payload.steps,
        )
    except Exception as exc:  # noqa: BLE001 - mapped to a typed HTTP error
        raise _error(exc) from exc
    return run.model_dump(mode="json")


@router.get("/runs")
def harness_list_runs(
    session_id: str | None = Query(default=None),
    state: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> list[dict[str, Any]]:
    runs = _service(db, settings).list_runs(session_id=session_id, state=state, limit=limit)
    return [run.model_dump(mode="json") for run in runs]


@router.get("/runs/{run_id}")
def harness_get_run(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        return _service(db, settings).view(run_id).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.post("/runs/{run_id}/execute")
def harness_execute_run(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        return _service(db, settings).execute(run_id).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.post("/runs/{run_id}/resume")
def harness_resume_run(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        return _service(db, settings).resume(run_id).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.post("/runs/{run_id}/cancel")
def harness_cancel_run(
    run_id: str,
    payload: HarnessCancelRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        return _service(db, settings).cancel(run_id, reason=payload.reason).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.post("/runs/{run_id}/steps/{step_key}/approve")
def harness_approve_step(
    run_id: str,
    step_key: str,
    payload: HarnessApprovalRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    try:
        return (
            _service(db, settings)
            .approve_step(run_id, step_key, actor=payload.actor, rationale=payload.rationale)
            .model_dump(mode="json")
        )
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc
