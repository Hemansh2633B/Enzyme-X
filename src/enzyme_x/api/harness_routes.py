"""REST surface for the execution harness (Milestone H1).

Thin wrappers over :class:`enzyme_x.harness.service.HarnessService`: no science
lives here, and no endpoint can approve its own action — approvals name the
actor and are recorded as EGIR ``research_decisions``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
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

#: Artifacts larger than this are refused over HTTP; download them from the data directory.
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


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


class HarnessPauseRequest(BaseModel):
    reason: str = Field(default="", max_length=2000)
    actor: str = Field(default="api", max_length=100)


class HarnessDecisionRequest(BaseModel):
    """A human decision on one approval-gated step. The API never decides on its own behalf."""

    actor: str = Field(min_length=1, max_length=100)
    decision: Literal["approve", "reject"] = "approve"
    rationale: str = Field(default="", max_length=2000)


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


# ---------------------------------------------------------------------------
# Production surface (Milestone 13): health, models, timeline, approvals,
# artefacts, report and MCP status. Reads are safe; the two mutations (pause,
# decision) name their actor and land in the EGIR event log.
# ---------------------------------------------------------------------------


@router.get("/health")
def harness_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Harness readiness: engines, checkpoints, policy, MCP and provider configuration."""

    from enzyme_x.harness import production

    return production.harness_health(db, settings, service=_service(db, settings))


@router.get("/models")
def harness_models(settings: Settings = Depends(get_settings_dep)) -> dict[str, Any]:
    """Provider and role routing. Environment-variable names only, never values."""

    from enzyme_x.harness import production

    return production.model_catalogue(settings)


@router.get("/requirements")
def harness_requirements(settings: Settings = Depends(get_settings_dep)) -> dict[str, Any]:
    """Which optional extras are actually installed in this deployment."""

    from enzyme_x.harness import production

    return production.requirements_for(settings)


@router.get("/runs/{run_id}/events")
def harness_run_events(
    run_id: str,
    limit: int = Query(default=400, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """The persisted event stream for one run plus its step and tool-call view."""

    from enzyme_x.harness import production

    try:
        return production.run_timeline(db, run_id, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.post("/runs/{run_id}/pause")
def harness_pause_run(
    run_id: str,
    payload: HarnessPauseRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Pause a live run. Resuming is ``POST /runs/{id}/resume``."""

    from enzyme_x.harness import production

    pause_request = payload or HarnessPauseRequest()
    try:
        view = production.pause(
            _service(db, settings),
            run_id,
            reason=pause_request.reason,
            actor=pause_request.actor,
        )
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc
    return view.model_dump(mode="json")


@router.get("/runs/{run_id}/report")
def harness_run_report(
    run_id: str,
    download: bool = Query(default=False),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> PlainTextResponse:
    """A reproducible Markdown report for one run (rendered from the stored rows)."""

    from enzyme_x.harness import production

    try:
        text = production.render_run_report(db, settings, run_id)
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc
    headers = (
        {"Content-Disposition": f'attachment; filename="harness-run-{run_id}.md"'}
        if download
        else None
    )
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8", headers=headers)


@router.get("/runs/{run_id}/artifacts")
def harness_run_artifacts(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Metadata for every artefact the run produced (contents are a separate download)."""

    from enzyme_x.harness import production

    try:
        return production.artefact_index(db, settings, run_id)
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc


@router.get("/runs/{run_id}/artifacts/{name}")
def harness_run_artifact_download(
    run_id: str,
    name: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> FileResponse:
    """Download one artefact. The path is resolved under the data directory, never trusted."""

    from enzyme_x.harness import production

    try:
        path: Path = production.resolve_artefact(db, settings, run_id, name)
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise HTTPException(
            status_code=413,
            detail="artefact is larger than the 64 MiB HTTP limit; read it from the data directory",
        )
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=path.name,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/approvals")
def harness_approvals(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """The approval queue: runs and steps waiting for a named human."""

    from enzyme_x.harness import production

    return production.approval_queue(db, limit=limit)


@router.post("/approvals/{run_id}/{step_key}")
def harness_decide(
    run_id: str,
    step_key: str,
    payload: HarnessDecisionRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Approve or reject one gated step as a named actor, recorded as an EGIR decision."""

    from enzyme_x.harness import production

    service = _service(db, settings)
    try:
        if payload.decision == "approve":
            view = service.approve_step(
                run_id, step_key, actor=payload.actor, rationale=payload.rationale
            )
        else:
            view = production.reject_step(
                service, run_id, step_key, actor=payload.actor, rationale=payload.rationale
            )
    except Exception as exc:  # noqa: BLE001
        raise _error(exc) from exc
    return view.model_dump(mode="json")


@router.get("/mcp/servers")
def harness_mcp_servers(settings: Settings = Depends(get_settings_dep)) -> dict[str, Any]:
    """Registered MCP servers, transports and tool counts. No credential value is returned."""

    from enzyme_x.harness import production

    return production.mcp_status(settings)
