"""The operations board over HTTP: where the project is, and what needs attention.

One payload for a human running the system — product facts, a computed readiness checklist, the
evaluation programme's progress (suite, latest run, trend, regression, failures, review queue),
the policy posture and the database snapshot. Reads only; nothing here mutates state.

Degradation is explicit: a missing run, an unreadable audit log or an uninitialised database each
produce a stated reason with the command that fixes it, not an exception and not a zero.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from enzyme_x.api.dependencies import get_db
from enzyme_x.config import Settings, get_settings

router = APIRouter(prefix="/operations", tags=["operations"])


def _settings_dep() -> Settings:
    return get_settings()


def _loaded(settings: Settings) -> Any:
    from enzyme_x.evaluation.suite import load_suite

    return load_suite(settings.evaluation_suite_file)


@router.get("/summary")
def operations_summary(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(_settings_dep)],
    history_limit: int = Query(12, ge=1, le=50),
) -> dict:
    """Everything the operations tab shows, in one request."""

    from enzyme_x.services.operations_board import operations_summary as build

    return build(
        settings=settings, loaded=_loaded(settings), session=db, history_limit=history_limit
    )


@router.get("/evaluation")
def operations_evaluation(
    settings: Annotated[Settings, Depends(_settings_dep)],
    history_limit: int = Query(12, ge=1, le=50),
) -> dict:
    """Just the evaluation programme: cheap enough to refresh after a run finishes."""

    from enzyme_x.services.operations_board import evaluation_progress

    return evaluation_progress(
        settings.evaluation_path, _loaded(settings), history_limit=history_limit
    )


__all__ = ["router"]
