"""REST surface for simulation backends and run provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.api.dependencies import get_db, get_settings_dep
from enzyme_x.api.simulation_schemas import (
    SimulationFeatureOut,
    SimulationRunOut,
    SimulationRunRequest,
)
from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError, NotFoundError
from enzyme_x.database.session import create_engine_and_sessionmaker
from enzyme_x.database.simulation_models import SimulationFeatureSet
from enzyme_x.simulation.errors import ArtifactChecksumError
from enzyme_x.simulation.gromacs import export_gromacs_bundle
from enzyme_x.simulation.service import SimulationService, run_to_dict, simulation_catalog

router = APIRouter(prefix="/simulation", tags=["simulation"])


def _service(db: Session, settings: Settings) -> SimulationService:
    return SimulationService(db, settings)


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, ArtifactChecksumError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, EnzymeXError):
        status = {2: 422, 3: 503, 4: 404}.get(exc.exit_code, 400)
        return HTTPException(status_code=status, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def _out(row: Any) -> SimulationRunOut:
    return SimulationRunOut(**run_to_dict(row))


def _execute_detached(run_id: str, settings: Settings) -> None:
    """Run queued work with a fresh session after the HTTP request ends."""

    engine, factory = create_engine_and_sessionmaker(settings)
    try:
        with factory() as session:
            SimulationService(session, settings).execute(run_id)
    finally:
        engine.dispose()


@router.get("/backends")
def simulation_backends(settings: Settings = Depends(get_settings_dep)) -> dict[str, Any]:
    """Inspect optional backends and actual host capabilities (read-only)."""

    _ = settings
    return simulation_catalog()


@router.post("/runs", status_code=202, response_model=SimulationRunOut)
def submit_simulation_run(
    payload: SimulationRunRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> SimulationRunOut:
    """Submit a computational run; POST requires the existing researcher role.

    The security middleware supplies RBAC and per-IP/key rate limiting. Set
    ``wait=true`` for a synchronous local run; otherwise a fresh-session
    background task executes the queued row.
    """

    assert payload.config is not None
    service = _service(db, settings)
    try:
        row = service.submit(
            payload.config,
            protein_identifier=payload.protein_id,
            structure_id=payload.structure_id,
        )
        if payload.wait:
            row = service.execute(row.id)
        else:
            background_tasks.add_task(_execute_detached, row.id, settings)
        return _out(row)
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/runs", response_model=list[SimulationRunOut])
def list_simulation_runs(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    engine: str | None = None,
    status: str | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> list[SimulationRunOut]:
    return [
        _out(row)
        for row in _service(db, settings).list(
            limit=limit, offset=offset, engine=engine, status=status
        )
    ]


@router.get("/runs/{run_id}", response_model=SimulationRunOut)
def poll_simulation_run(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> SimulationRunOut:
    service = _service(db, settings)
    try:
        row = service.get(run_id)
        service.verify_run_artifacts(row)
        return _out(row)
    except Exception as exc:
        raise _http(exc) from exc


@router.post("/runs/{run_id}/execute", response_model=SimulationRunOut)
def execute_simulation_run(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> SimulationRunOut:
    """Execute/retry a pending or failed run (researcher role required)."""

    service = _service(db, settings)
    try:
        return _out(service.execute(run_id))
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/runs/{run_id}/features", response_model=SimulationFeatureOut)
def simulation_run_features(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> SimulationFeatureOut:
    try:
        return SimulationFeatureOut(**_service(db, settings).features(run_id))
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/features/{protein_id}")
def stored_simulation_features(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Fetch the latest versioned Phase 2 simulation feature set."""

    query = (
        select(SimulationFeatureSet)
        .where(
            SimulationFeatureSet.protein_id == protein_id,
            SimulationFeatureSet.category == "simulation_mechanistic",
        )
        .order_by(SimulationFeatureSet.created_at.desc())
        .limit(1)
    )
    row = db.scalar(query)
    if row is None:
        raise HTTPException(status_code=404, detail="simulation feature set not found")
    if row.artifact_path:
        path = Path(row.artifact_path)
        if not path.is_absolute() and not path.exists():
            path = settings.data_dir / path
        if not path.is_file():
            raise HTTPException(status_code=409, detail="simulation feature artifact is missing")
        import hashlib

        if (
            row.artifact_checksum
            and hashlib.sha256(path.read_bytes()).hexdigest() != row.artifact_checksum
        ):
            raise HTTPException(
                status_code=409, detail="simulation feature artifact checksum mismatch"
            )
    return {
        "protein_id": protein_id,
        "feature_schema_version": row.feature_schema_version,
        "category": row.category,
        "record_type": "computational_prediction",
        "run_id": row.run_id,
        "config_hash": row.config_hash,
        "artifact_path": row.artifact_path,
        "artifact_checksum": row.artifact_checksum,
        "features": (row.metadata_ or {}).get("features", {}),
        "availability": (row.metadata_ or {}).get("availability", {}),
        "masks": (row.metadata_ or {}).get("masks", {}),
        "metadata": row.metadata_ or {},
    }


@router.post("/export-gromacs")
def export_simulation_gromacs(
    payload: SimulationRunRequest,
    settings: Settings = Depends(get_settings_dep),
) -> dict[str, Any]:
    """Export an HPC bundle; this endpoint never launches GROMACS."""

    assert payload.config is not None
    config = payload.config.model_copy(update={"engine": "gromacs"})
    try:
        metadata = dict(config.metadata)
        return export_gromacs_bundle(
            config,
            output_dir=config.output_dir,
            nodes=int(metadata.get("nodes", 1)),
            ranks_per_node=int(metadata.get("ranks_per_node", 1)),
            threads_per_rank=int(metadata.get("threads_per_rank", 1)),
        )
    except Exception as exc:
        raise _http(exc) from exc


__all__ = ["router"]
