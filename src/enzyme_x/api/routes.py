"""Versioned REST routes for Enzyme-X.

Read-focused Phase 1 API: validated response schemas, pagination, filters,
database-session dependency injection. No arbitrary queries are exposed.
One mutation is provided: evidence review (accept/reject/clarify), which is
the human-verification step of the extraction pipeline.
"""

from __future__ import annotations

from pathlib import Path as _Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel
from pydantic import Field as PydField
from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.api.dependencies import get_db, get_session_factory
from enzyme_x.api.schemas import (
    DatasetOut,
    EvidenceOut,
    ExperimentOut,
    HealthResponse,
    IngestionRunOut,
    OrganismOut,
    PageOut,
    ProteinAssociationOut,
    ProteinDetailOut,
    ProteinOut,
    PublicationOut,
    SourceOut,
    SubstrateOut,
)
from enzyme_x.core.enums import ReviewStatus
from enzyme_x.core.exceptions import EnzymeXError, NotFoundError
from enzyme_x.database.models import Experiment, Protein
from enzyme_x.database.repositories import (
    DatasetRepository,
    EvidenceRepository,
    ExperimentRepository,
    IngestionRunRepository,
    OrganismRepository,
    PublicationRepository,
    SourceRepository,
    SubstrateRepository,
)
from enzyme_x.services.proteins import ProteinService

router = APIRouter()


def _not_found(exc: EnzymeXError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    from enzyme_x import __version__

    try:
        db.execute(select(1))
        database = "ok"
    except Exception:  # noqa: BLE001
        database = "unavailable"
    return HealthResponse(
        status="ok" if database == "ok" else "degraded", version=__version__, database=database
    )


# -- sources -----------------------------------------------------------------
@router.get("/sources", response_model=list[SourceOut])
def list_sources(db: Session = Depends(get_db)) -> list[SourceOut]:
    rows = SourceRepository(db).list()
    return [SourceOut.model_validate(r) for r in rows]


@router.get("/sources/status", response_model=list[SourceOut])
def sources_status(db: Session = Depends(get_db)) -> list[SourceOut]:
    return list_sources(db=db)


# -- proteins ------------------------------------------------------------------
def _protein_out(protein: Protein) -> ProteinOut:
    return ProteinOut(
        id=protein.id,
        name=protein.name,
        synonyms=list(protein.synonyms or []),
        sequence_length=protein.sequence_length,
        sequence_md5=protein.sequence_md5,
        has_sequence=protein.sequence is not None,
        uniprot_accession=protein.uniprot_accession,
        uniprot_id=protein.uniprot_id,
        accessions=list(protein.accessions or []),
        gene_names=list(protein.gene_names or []),
        ec_numbers=list(protein.ec_numbers or []),
        protein_family=protein.protein_family,
        organism_id=protein.organism_id,
        strain_identifier=protein.strain_identifier,
        verified=protein.verified,
        source=protein.source,
        source_id=protein.source_id,
        source_url=protein.source_url,
        associations=[
            ProteinAssociationOut(
                substrate_id=a.substrate_id,
                oligomer_only=a.oligomer_only,
                verified=a.verified,
                evidence_type=a.evidence_type,
                supporting_publication_dois=list(a.supporting_publication_dois or []),
            )
            for a in (protein.associations or [])
        ],
        created_at=protein.created_at,
        updated_at=protein.updated_at,
    )


@router.get("/proteins", response_model=PageOut)
def list_proteins(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    substrate: str | None = None,
    organism: str | None = None,
    verified: bool | None = None,
    has_sequence: bool | None = None,
    q: str | None = None,
    uniprot_accession: str | None = None,
    db: Session = Depends(get_db),
) -> PageOut:
    service = ProteinService(db)
    proteins = service.list(
        limit=limit,
        offset=offset,
        substrate=substrate,
        organism=organism,
        verified=verified,
        has_sequence=has_sequence,
        query=q,
        uniprot_accession=uniprot_accession,
    )
    return PageOut(
        limit=limit,
        offset=offset,
        items=[_protein_out(p).model_dump(mode="json") for p in proteins],
    )


@router.get("/proteins/{protein_id}", response_model=ProteinDetailOut)
def get_protein(protein_id: str, db: Session = Depends(get_db)) -> ProteinDetailOut:
    service = ProteinService(db)
    try:
        protein = service.get(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    base = _protein_out(protein)
    return ProteinDetailOut(
        **base.model_dump(),
        sequence=protein.sequence,
        organism=OrganismOut.model_validate(protein.organism) if protein.organism else None,
        annotations=dict(protein.annotations or {}),
        external_refs=dict(protein.external_refs or {}),
        publication_ids=[p.id for p in (protein.publications or [])],
    )


# -- organisms / substrates ------------------------------------------------------
@router.get("/organisms", response_model=PageOut)
def list_organisms(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageOut:
    rows = OrganismRepository(db).list(limit=limit, offset=offset)
    return PageOut(
        limit=limit,
        offset=offset,
        items=[OrganismOut.model_validate(r).model_dump(mode="json") for r in rows],
    )


@router.get("/substrates", response_model=list[SubstrateOut])
def list_substrates(db: Session = Depends(get_db)) -> list[SubstrateOut]:
    rows = SubstrateRepository(db).list()
    return [SubstrateOut.model_validate(r) for r in rows]


# -- publications ------------------------------------------------------------------
@router.get("/publications", response_model=PageOut)
def list_publications(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    q: str | None = None,
    year: int | None = None,
    protein_id: str | None = None,
    db: Session = Depends(get_db),
) -> PageOut:
    rows = PublicationRepository(db).list(
        limit=limit, offset=offset, query=q, year=year, protein_id=protein_id
    )
    return PageOut(
        limit=limit,
        offset=offset,
        items=[PublicationOut.model_validate(r).model_dump(mode="json") for r in rows],
    )


@router.get("/publications/{publication_id}", response_model=PublicationOut)
def get_publication(publication_id: str, db: Session = Depends(get_db)) -> PublicationOut:
    publication = PublicationRepository(db).resolve(publication_id)
    if publication is None:
        raise HTTPException(status_code=404, detail=f"Publication not found: {publication_id!r}")
    return PublicationOut.model_validate(publication)


# -- experiments --------------------------------------------------------------------
@router.get("/experiments", response_model=PageOut)
def list_experiments(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    protein_id: str | None = None,
    substrate: str | None = None,
    endpoint: str | None = None,
    db: Session = Depends(get_db),
) -> PageOut:
    rows = ExperimentRepository(db).list(
        limit=limit,
        offset=offset,
        protein_id=protein_id,
        substrate=substrate,
        endpoint=endpoint,
    )
    return PageOut(
        limit=limit,
        offset=offset,
        items=[ExperimentOut.model_validate(r).model_dump(mode="json") for r in rows],
    )


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def get_experiment(experiment_id: str, db: Session = Depends(get_db)) -> ExperimentOut:
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_id!r}")
    return ExperimentOut.model_validate(experiment)


# -- evidence -------------------------------------------------------------------------
class EvidenceReviewRequest(BaseModel):
    status: ReviewStatus = PydField(description="accepted | rejected | requires_clarification")
    note: str | None = None


@router.get("/evidence", response_model=PageOut)
def list_evidence(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    protein_id: str | None = None,
    review_status: str | None = None,
    evidence_type: str | None = None,
    claim_type: str | None = None,
    db: Session = Depends(get_db),
) -> PageOut:
    rows = EvidenceRepository(db).list(
        limit=limit,
        offset=offset,
        protein_id=protein_id,
        review_status=review_status,
        evidence_type=evidence_type,
        claim_type=claim_type,
    )
    return PageOut(
        limit=limit,
        offset=offset,
        items=[EvidenceOut.model_validate(r).model_dump(mode="json") for r in rows],
    )


# NOTE: literal /evidence/imports must be registered BEFORE the
# parameterized /evidence/{claim_id} route, or Starlette matches
# "imports" as a claim id (regression found in live testing).
@router.get("/evidence/imports")
def evidence_list_imports(
    db: Session = Depends(get_db), limit: int = Query(50, ge=1, le=200)
) -> list[dict]:
    from enzyme_x.database.repositories import IntelligenceRepository

    try:
        return [_import_out(r) for r in IntelligenceRepository(db).list_imports(limit=limit)]
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/evidence/{claim_id}", response_model=EvidenceOut)
def get_evidence(claim_id: str, db: Session = Depends(get_db)) -> EvidenceOut:
    try:
        claim = EvidenceRepository(db).get_or_404(claim_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return EvidenceOut.model_validate(claim)


@router.post("/evidence/{claim_id}/review", response_model=EvidenceOut)
def review_evidence(
    claim_id: str,
    payload: EvidenceReviewRequest,
    db: Session = Depends(get_db),
) -> EvidenceOut:
    try:
        claim = EvidenceRepository(db).get_or_404(claim_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    claim.review_status = payload.status.value
    claim.review_note = payload.note
    db.commit()
    db.refresh(claim)
    return EvidenceOut.model_validate(claim)


# -- runs / datasets ---------------------------------------------------------------------
@router.get("/ingestion-runs", response_model=PageOut)
def list_ingestion_runs(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageOut:
    rows = IngestionRunRepository(db).list(limit=limit, offset=offset)
    return PageOut(
        limit=limit,
        offset=offset,
        items=[IngestionRunOut.model_validate(r).model_dump(mode="json") for r in rows],
    )


@router.get("/datasets", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetOut]:
    rows = DatasetRepository(db).list()
    return [DatasetOut.model_validate(r) for r in rows]


__all__ = ["router"]


# -- protein intelligence (Phase 2) ---------------------------------------------------
from typing import Any as _Any  # noqa: E402

from enzyme_x.api.dependencies import get_settings_dep as _get_settings_dep  # noqa: E402
from enzyme_x.config import Settings as _Settings  # noqa: E402


def _intelligence_service(db: Session, settings: _Settings) -> _Any:
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    return ProteinIntelligenceService(db, settings=settings)


class AnalyzeRequest(BaseModel):
    save: bool = True


class EmbeddingGenerateRequest(BaseModel):
    protein_ids: list[str] = PydField(default_factory=list)
    all_with_sequence: bool = False
    model_name: str | None = None
    force: bool = False


class StructureSearchRequest(BaseModel):
    sources: list[str] = PydField(default_factory=lambda: ["rcsb", "alphafold"])
    include_sequence_search: bool = False
    limit: int = 5


class StructureFeaturesRequest(BaseModel):
    source: str
    external_id: str
    model_version: str | None = None
    with_dssp: bool = False
    with_freesasa: bool = False


class StructureActionRequest(BaseModel):
    source: str
    external_id: str
    model_version: str | None = None


@router.get("/proteins/{protein_id}/sequence-analysis")
def get_sequence_analysis(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        return service.validate_protein(protein_id, save=False)
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/proteins/{protein_id}/features")
def get_protein_features(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        features = service.get_features(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    if not features:
        try:
            result = service.analyze_protein(protein_id, save=True)
            return result
        except NotFoundError as exc:
            raise _not_found(exc) from exc
    return {"features": [f.model_dump(mode="json") for f in features]}


@router.get("/proteins/{protein_id}/embeddings")
def get_protein_embeddings(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        protein = service.get_protein(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return {
        "embeddings": [
            {
                "id": row.id,
                "model_name": row.model_name,
                "model_id": row.model_id,
                "model_revision": row.model_revision,
                "tokenizer_revision": row.tokenizer_revision,
                "dimension": row.dimension,
                "layer_index": row.layer_index,
                "pooling": row.pooling,
                "model_type": row.model_type,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "is_chunked": row.is_chunked,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in service.repo.embeddings_for(protein.id)
        ]
    }


@router.get("/proteins/{protein_id}/structures")
def get_protein_structures(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        protein = service.get_protein(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return {
        "structures": [
            {
                "id": row.id,
                "external_id": row.external_id,
                "source": row.source,
                "classification": row.classification,
                "title": row.title,
                "experimental_method": row.experimental_method,
                "resolution": row.resolution,
                "model_version": row.model_version,
                "coverage": row.coverage,
                "sequence_mapping_status": row.sequence_mapping_status,
                "confidence_metadata": row.confidence_metadata,
                "experimental_metadata": row.experimental_metadata,
                "analyses": [
                    {
                        "chain_id": a.chain_id,
                        "coverage": a.coverage,
                        "identical_coverage": a.identical_coverage,
                        "resolved_residue_count": a.resolved_residue_count,
                        "missing_residues": a.missing_residues,
                        "confidence_summary": a.confidence_summary,
                        "confidence_kind": a.confidence_kind,
                    }
                    for a in service.repo.structure_analyses_for(row.id)
                ],
            }
            for row in service.repo.structures_for(protein.id)
        ]
    }


@router.get("/proteins/{protein_id}/intelligence")
def get_protein_intelligence(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        return service.get_profile(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/proteins/{protein_id}/multimodal")
def get_protein_multimodal(
    protein_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    """Grouped multimodal profile: modalities preserved, never merged.

    Embeddings keyed by model, structural features tied to their
    structure/classification, interaction hypotheses labelled
    computational. Missing modalities are reported as absent.
    """
    service = _intelligence_service(db, settings)
    try:
        return service.get_multimodal_profile(protein_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/proteins/{protein_id}/structures/features")
def extract_protein_structure_features(
    protein_id: str,
    payload: StructureFeaturesRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    """Extract versioned structural features for one stored structure.

    Fast local computation (coordinate parsing/alignment); optional
    DSSP/FreeSASA layers run only when requested and available.
    Long-running structure *prediction* intentionally stays on the
    CLI/HPC-worker path (never blocking HTTP).
    """
    service = _intelligence_service(db, settings)
    try:
        return service.extract_structural_features(
            protein_id,
            source=payload.source,
            external_id=payload.external_id,
            model_version=payload.model_version,
            run_dssp=payload.with_dssp,
            run_freesasa=payload.with_freesasa,
        )
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/proteins/{protein_id}/analyze")
def analyze_protein(
    protein_id: str,
    payload: AnalyzeRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    save = payload.save if payload else True
    try:
        return service.analyze_protein(protein_id, save=save)
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/proteins/{protein_id}/structures/search")
async def search_protein_structures(
    protein_id: str,
    payload: StructureSearchRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    body = payload or StructureSearchRequest()
    try:
        results = await service.search_structures(
            protein_id,
            sources=tuple(body.sources),
            include_sequence_search=body.include_sequence_search,
            limit=body.limit,
        )
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return {"structures": results}


@router.post("/proteins/{protein_id}/structures/download")
async def download_protein_structure(
    protein_id: str,
    payload: StructureActionRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        return await service.download_structure(
            protein_id,
            source=payload.source,
            external_id=payload.external_id,
            model_version=payload.model_version,
        )
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/proteins/{protein_id}/structures/analyze")
def analyze_protein_structure(
    protein_id: str,
    payload: StructureActionRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    try:
        return service.analyze_structure(
            protein_id,
            source=payload.source,
            external_id=payload.external_id,
            model_version=payload.model_version,
        )
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/models")
def list_models(
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    return {"models": service.models_info()}


@router.get("/models/registry")
def model_registry() -> dict:
    """Unified model cards with local availability probes (read-only).

    Availability is probed live (imports/executables); nothing is downloaded
    and gated models report their blockers instead of failing silently.
    """
    from enzyme_x.model_zoo.registry import probe_all_models

    return {"models": probe_all_models()}


@router.get("/models/{model_key}")
def model_detail(model_key: str) -> dict:
    """Single model card with its live availability probe (read-only)."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.model_zoo.registry import probe_model

    try:
        return probe_model(model_key)
    except EnzymeXError as exc:
        raise _not_found(exc) from exc


@router.get("/tools/status")
def tools_status(
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """External structural-bioinformatics tool availability (read-only)."""
    from enzyme_x.protein_intelligence.structures.tools import tool_availability

    return {"tools": tool_availability(settings)}


@router.get("/hpc/hardware")
def hpc_hardware() -> dict:
    """Discovered local hardware/scheduler/tool availability (read-only)."""
    from enzyme_x.hpc.hardware import discover_hardware

    hw = discover_hardware()

    def _present(mapping: dict) -> dict[str, bool]:
        return {k: bool(v) for k, v in (mapping or {}).items()}

    return {
        "platform": hw.get("platform"),
        "python_version": hw.get("python_version"),
        "cpu_count": hw.get("cpu_count"),
        "ram_bytes": hw.get("ram_bytes"),
        "disk_free_bytes": hw.get("disk_free_bytes"),
        "gpus": hw.get("gpus") or [],
        "schedulers_available": _present(hw.get("schedulers") or {}),
        "containers_available": _present(hw.get("containers") or {}),
        "tools_available": _present(hw.get("tools") or {}),
        "workflow_engines_available": _present(hw.get("workflow_engines") or {}),
        "cpu": hw.get("cpu"),
        "memory": hw.get("memory"),
        "gpu_runtime": hw.get("gpu_runtime"),
        "slurm": hw.get("slurm"),
        "recommended_profile": hw.get("recommended_profile"),
        "unsupported_requirements": hw.get("unsupported_requirements") or [],
    }


@router.get("/hpc/plan")
def hpc_resource_plan() -> dict:
    """Workload->resource plan for the discovered hardware (read-only)."""
    from enzyme_x.hpc.hardware import resource_plan

    return resource_plan()


@router.get("/hpc/resources")
def hpc_resources(
    workload: str = Query(default="embedding"),
    n_items: int = Query(default=0, ge=0),
) -> dict:
    """Resource-aware plan for a workload on this host (read-only)."""
    from enzyme_x.hpc.resource_planner import WORKLOAD_TYPES, plan_workload

    if workload not in WORKLOAD_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"unknown workload {workload!r}; expected one of {list(WORKLOAD_TYPES)}",
        )
    return plan_workload(workload, n_items=n_items)


def _hpc_store(settings: _Settings):
    from enzyme_x.hpc.jobs import JobStore

    return JobStore(settings.data_dir / "hpc" / "jobs")


@router.get("/hpc/jobs")
def hpc_jobs_list(
    settings: _Settings = Depends(_get_settings_dep),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict:
    """Recorded HPC job records, newest first (read-only)."""
    from enzyme_x.hpc.monitoring import execution_report

    store = _hpc_store(settings)
    jobs = [job.to_dict() for job in store.list(limit=limit)]
    return {
        "jobs": jobs,
        "count": len(jobs),
        "by_status": store.count_by_status(),
        "execution_report": execution_report(settings.data_dir / "hpc" / "jobs", limit=limit),
    }


@router.get("/hpc/jobs/{job_id}")
def hpc_job_detail(job_id: str, settings: _Settings = Depends(_get_settings_dep)) -> dict:
    """One job record plus its task state when locally executed."""

    store = _hpc_store(settings)
    record = store.load(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown HPC job {job_id!r}")
    payload = record.to_dict()
    if record.work_dir:
        from enzyme_x.hpc.executor import read_task_state

        payload["task_state"] = read_task_state(_Path(record.work_dir).parent, record.task_id)
    return payload


@router.post("/hpc/jobs/{job_id}/cancel")
def hpc_job_cancel(job_id: str, settings: _Settings = Depends(_get_settings_dep)) -> dict:
    """Cancel a queued local job (completed jobs cannot be cancelled)."""
    from enzyme_x.hpc.scheduler import LocalScheduler

    store = _hpc_store(settings)
    record = store.load(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown HPC job {job_id!r}")
    scheduler = LocalScheduler(
        settings.data_dir / "hpc" / "jobs", settings.data_dir / "hpc" / "tasks"
    )
    scheduler.store = store
    try:
        updated = scheduler.cancel(job_id)
    except EnzymeXError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return updated.to_dict()


@router.get("/hpc/benchmarks")
def hpc_benchmarks(settings: _Settings = Depends(_get_settings_dep)) -> dict:
    """Last persisted benchmark-suite report.

    Benchmarks are never executed inside an HTTP handler; run
    `enzyme-x hpc benchmark` to produce the report this endpoint reads.
    """
    import json as _json

    report_path = settings.data_dir / "hpc" / "reports" / "benchmark_suite.json"
    if not report_path.is_file():
        return {
            "report": None,
            "detail": (
                "no benchmark report recorded yet; run `enzyme-x hpc benchmark` "
                "(benchmarks are executed via CLI/scheduler, never in HTTP handlers)"
            ),
        }
    try:
        return {"report": _json.loads(report_path.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {"report": None, "detail": "benchmark report exists but is unreadable"}


@router.get("/datasets/audit")
def datasets_audit(db: Session = Depends(get_db)) -> dict:
    """Experimental-data quality audit: counts + condition missingness."""
    from enzyme_x.datasets.audit import audit_database

    return audit_database(db)


@router.get("/model-executions")
def list_model_executions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> _Any:
    service = _intelligence_service(db, settings)
    return {"executions": service.list_executions(limit=limit, offset=offset)}


def _run_embedding_batch(
    factory: _Any,
    settings: _Settings,
    execution_id: str,
    identifiers: list[str],
    config: _Any,
    force: bool,
) -> None:
    """Background worker: opens its own session and runs the resumable batch."""
    from enzyme_x.database.protein_models import ModelExecution
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    session = factory()
    try:
        service = ProteinIntelligenceService(session, settings=settings)
        execution = session.get(ModelExecution, execution_id)
        service.generate_embeddings_batch(
            identifiers, config=config, force=force, execution=execution
        )
    finally:
        session.close()


@router.post("/embeddings/generate", status_code=202)
def generate_embeddings(
    payload: EmbeddingGenerateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
    factory: _Any = Depends(get_session_factory),
) -> _Any:
    """Queue a resumable embedding batch; returns immediately with an execution id."""
    service = _intelligence_service(db, settings)
    identifiers = list(payload.protein_ids)
    if payload.all_with_sequence:
        identifiers = [p.id for p in service.proteins_with_sequences()]
    if not identifiers:
        raise HTTPException(status_code=422, detail="provide protein_ids or all_with_sequence=true")
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    config = EmbeddingModelConfig.from_settings(settings)
    if payload.model_name:
        config = config.model_copy(update={"model_name": payload.model_name})
    execution = service.new_execution(
        model_name=config.model_name,
        model_id=config.model_id,
        device=config.device,
        dtype=config.dtype,
        configuration=config.as_dict(),
        input_count=len(identifiers),
    )
    background_tasks.add_task(
        _run_embedding_batch,
        factory,
        settings,
        execution.id,
        identifiers,
        config,
        payload.force,
    )
    return {
        "execution_id": execution.id,
        "status": execution.status,
        "input_count": len(identifiers),
        "model_name": config.model_name,
        "note": "Run is queued and resumable; poll /model-executions for progress.",
    }


# -- prediction / regression (Phase 3) ---------------------------------------------------
def _prediction_service(db: Session, settings: _Settings):
    from enzyme_x.prediction.service import PredictionService

    return PredictionService(db, settings=settings)


def _prediction_error(exc: Exception) -> HTTPException:
    from enzyme_x.core.exceptions import EnzymeXError, NotFoundError

    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, EnzymeXError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


class DatasetBuildRequest(BaseModel):
    target_key: str
    aggregation: str = "median"
    embedding_model_name: str | None = None
    cluster_threshold: float | None = None


class OptimizeRequest(BaseModel):
    target_key: str = "tpa_release"
    model_key: str = "ridge"
    n_trials: int = 12
    seed: int | None = None
    strategy: str = "sequence_cluster"
    locked_test_fraction: float = 0.2
    dataset_id: str | None = None


class CompareRunsRequest(BaseModel):
    run_a: str
    run_b: str


class TrainRequest(BaseModel):
    target_key: str
    dataset_id: str | None = None
    dataset_version: int | None = None
    model_keys: list[str] | None = None
    feature_config_ids: list[str] | None = None
    split_strategy: str = "sequence_cluster"
    target_transform: str = "auto"
    seed: int | None = None
    n_splits: int = 5
    locked_test_fraction: float = 0.0
    evaluate_locked_test: bool = False
    alpha: float = 0.1


class ChampionRequest(BaseModel):
    target_key: str
    metric: str = "rmse"


class PredictRequest(BaseModel):
    protein_id: str
    model_id: str | None = None
    target_key: str | None = None
    conditions: dict = PydField(default_factory=dict)


@router.get("/prediction/targets")
def prediction_list_targets(
    db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> list[dict]:
    try:
        return _prediction_service(db, settings).register_targets()
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/audit")
def prediction_audit(
    db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    try:
        return _prediction_service(db, settings).audit()
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/data/import-pazy")
def prediction_import_pazy(
    db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    """Download (checksum-verified) + import the latest PAZy assay archive."""
    try:
        return _prediction_service(db, settings).import_pazy()
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/datasets/build")
def prediction_build_dataset(
    payload: DatasetBuildRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _prediction_service(db, settings).build_dataset(
            payload.target_key,
            aggregation=payload.aggregation,
            embedding_model_name=payload.embedding_model_name,
            cluster_threshold=payload.cluster_threshold,
        )
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/datasets")
def prediction_list_datasets(
    target_key: str | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> list[dict]:
    try:
        return _prediction_service(db, settings).list_datasets(target_key)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/datasets/{dataset_id}")
def prediction_get_dataset(
    dataset_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    try:
        return _prediction_service(db, settings).get_dataset(dataset_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/training-runs")
def prediction_train(
    payload: TrainRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """Train/evaluate models. Synchronous; prefer the CLI for large real datasets."""
    try:
        return _prediction_service(db, settings).train_runs(
            target_key=payload.target_key,
            dataset_id=payload.dataset_id,
            dataset_version=payload.dataset_version,
            model_keys=payload.model_keys,
            feature_config_ids=payload.feature_config_ids,
            split_strategy=payload.split_strategy,
            target_transform=payload.target_transform,
            seed=payload.seed,
            n_splits=payload.n_splits,
            locked_test_fraction=payload.locked_test_fraction,
            evaluate_locked_test=payload.evaluate_locked_test,
            alpha=payload.alpha,
        )
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/training-runs")
def prediction_list_runs(
    target_key: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> list[dict]:
    try:
        return _prediction_service(db, settings).list_runs(target_key, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/training-runs/{run_id}")
def prediction_get_run(
    run_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    try:
        return _prediction_service(db, settings).get_run(run_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/experiments")
def prediction_experiments_list(
    target_key: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> list[dict]:
    """Experiment-registry view over training runs (Sprint 5F)."""
    try:
        return _prediction_service(db, settings).list_runs(target_key, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/experiments/{run_id}")
def prediction_experiment_manifest(
    run_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    """Sealed unified experiment manifest for one run."""
    try:
        return _prediction_service(db, settings).experiment_manifest(run_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/comparisons")
def prediction_compare_runs(
    payload: CompareRunsRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """Equivalence-checked run comparison (champion promotion is protocol-bound)."""
    try:
        return _prediction_service(db, settings).compare_runs(payload.run_a, payload.run_b)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/optimization")
def prediction_optimize(
    payload: OptimizeRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """Optuna study on training rows only.

    Synchronous and budget-bounded like training-runs; for large trial
    budgets use the CLI/scheduler path (`enzyme-x prediction optimize`).
    Locked test rows are excluded before the study starts.
    """
    try:
        return _prediction_service(db, settings).optimize(
            payload.target_key,
            payload.model_key,
            n_trials=payload.n_trials,
            seed=payload.seed,
            dataset_id=payload.dataset_id,
            strategy=payload.strategy,
            locked_test_fraction=payload.locked_test_fraction,
        )
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/uncertainty/methods")
def prediction_uncertainty_methods() -> dict:
    """Uncertainty method catalogue with Sprint 5 validity audit."""
    return {
        "methods": [
            {
                "key": "group_disjoint_split_conformal",
                "claim": "marginal coverage over exchangeable groups",
                "use_for": "unseen-protein / unseen-publication claims",
            },
            {
                "key": "split_conformal_oof_absolute_residuals",
                "claim": (
                    "approximate width (OOF residuals are not an independent calibration sample)"
                ),
                "use_for": "model comparison on identical folds",
            },
            {
                "key": "cross_conformal_leave_fold_out_oof",
                "claim": "approximate; per-point widths exclude the point's fold",
                "use_for": "per-point intervals from existing CV runs",
            },
            {
                "key": "ensemble_spread",
                "claim": "member disagreement signal only",
                "use_for": "secondary uncertainty diagnostic",
            },
            {
                "key": "gaussian_process_variance",
                "claim": "model-based posterior variance; requires calibration",
                "use_for": "small-data probabilistic regression",
            },
        ],
        "note": "high uncertainty means insufficient confidence, never high degradation activity",
    }


@router.get("/prediction/uncertainty/runs/{run_id}")
def prediction_uncertainty_audit(
    run_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    """Coverage audit computed from a run's stored OOF predictions."""
    try:
        return _prediction_service(db, settings).uncertainty_audit(run_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/models")
def prediction_list_models(
    target_key: str | None = None,
    status: str | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> list[dict]:
    try:
        return _prediction_service(db, settings).list_models(target_key, status=status)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.get("/prediction/models/{model_id}")
def prediction_get_model(
    model_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    try:
        return _prediction_service(db, settings).get_model(model_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/models/champion")
def prediction_select_champion(
    payload: ChampionRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """Register + promote the best leakage-safe run (by OOF CV metric) as champion."""
    try:
        return _prediction_service(db, settings).select_champion(
            payload.target_key, metric=payload.metric
        )
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/models/{model_id}/promote")
def prediction_promote_model(
    model_id: str, db: Session = Depends(get_db), settings: _Settings = Depends(_get_settings_dep)
) -> dict:
    try:
        return _prediction_service(db, settings).promote_model(model_id)
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


@router.post("/prediction/predict")
def prediction_predict(
    payload: PredictRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _prediction_service(db, settings).predict(
            protein_id=payload.protein_id,
            model_id=payload.model_id,
            target_key=payload.target_key,
            conditions=payload.conditions,
        )
    except Exception as exc:  # noqa: BLE001
        raise _prediction_error(exc) from exc


# -- autonomous research (Phase 4) -----------------------------------------------------
def _research_service(db: Session, settings: _Settings):  # type: ignore[no-untyped-def]
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    return ResearchOrchestrator(db, settings=settings)


def _research_error(exc: Exception) -> HTTPException:
    from enzyme_x.core.exceptions import EnzymeXError, NotFoundError

    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, EnzymeXError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


class ResearchSessionCreate(BaseModel):
    objective: str
    llm_enabled: bool = False
    # Milestone 10: naming a workflow turns this EGIR session into a workflow session.
    workflow: str | None = None
    approver: str | None = None
    approvals: dict[str, str] | None = None
    inputs: dict[str, _Any] | None = None
    budget: dict[str, _Any] | None = None


class ResearchRunRequest(BaseModel):
    max_iterations: int | None = None


class ResearchReviewRequest(BaseModel):
    action: str
    reviewer: str = "local-reviewer"
    rationale: str = ""


class ResearchApplyRequest(BaseModel):
    actor: str = "local-reviewer"


class ResearchRollbackRequest(BaseModel):
    actor: str = "local-reviewer"
    rationale: str = ""


class ResearchCancelRequest(BaseModel):
    reason: str = ""


class ResearchPromoteRequest(BaseModel):
    actor: str = "local-reviewer"


def _claim_out(claim) -> dict:  # type: ignore[no-untyped-def]
    return {
        "id": claim.id,
        "session_id": claim.session_id,
        "iteration_id": claim.iteration_id,
        "publication_id": claim.publication_id,
        "protein_id": claim.protein_id,
        "substrate_id": claim.substrate_id,
        "substrate_name": claim.substrate_name,
        "material_category": claim.material_category,
        "claim_type": claim.claim_type,
        "endpoint": claim.endpoint,
        "value": claim.value,
        "value_text": claim.value_text,
        "unit": claim.unit,
        "conditions": claim.conditions,
        "assay_method": claim.assay_method,
        "degradation_products": claim.degradation_products,
        "extracted_text": claim.extracted_text,
        "evidence_type": claim.evidence_type,
        "evidence_category": claim.evidence_category,
        "extraction_method": claim.extraction_method,
        "confidence": claim.confidence,
        "status": claim.status,
        "review_status": claim.review_status,
        "verification": claim.verification,
        "eligibility": claim.eligibility,
        "applied_experiment_id": claim.applied_experiment_id,
        "applied_evidence_claim_id": claim.applied_evidence_claim_id,
        "created_at": claim.created_at.isoformat() if claim.created_at else None,
        "updated_at": claim.updated_at.isoformat() if claim.updated_at else None,
    }


def _session_out(row) -> dict:  # type: ignore[no-untyped-def]
    config = dict(row.config or {})
    return {
        "id": row.id,
        "objective": row.objective,
        "status": row.status,
        "current_iteration": row.current_iteration,
        "termination_reason": row.termination_reason,
        "llm_enabled": row.llm_enabled,
        "correlation_id": row.correlation_id,
        "budgets": row.budgets,
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        "workflow": config.get("workflow"),
    }


@router.get("/research/sessions")
def research_list_sessions(
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        return [
            _session_out(r)
            for r in ResearchRepository(db).list_sessions(limit=limit, offset=offset)
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions", status_code=201)
def research_create_session(
    payload: ResearchSessionCreate,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        if payload.workflow:
            # A workflow session is an ordinary EGIR session row with a workflow block.
            created = _workflow_service(db, settings).create_session(
                payload.objective,
                workflow=payload.workflow,
                approver=payload.approver,
                approvals=payload.approvals,
                inputs=payload.inputs,
                budget=payload.budget,
                llm_enabled=payload.llm_enabled,
            )
            row = ResearchRepository(db).get_session(created["session_id"])
            return {**_session_out(row), "workflow": created}
        row = _research_service(db, settings).create_session(
            payload.objective, config={"enabled": payload.llm_enabled}
        )
        return _session_out(row)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}")
def research_get_session(
    session_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _research_service(db, settings).session_summary(session_id)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/run")
def research_run_session(
    session_id: str,
    payload: ResearchRunRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        service = _research_service(db, settings)
        max_iterations = payload.max_iterations if payload else None
        finished = service.run(session_id, max_iterations=max_iterations)
        return service.session_summary(finished.id)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/cancel")
def research_cancel_session(
    session_id: str,
    payload: ResearchCancelRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        reason = payload.reason if payload else ""
        return _session_out(
            _research_service(db, settings).cancel_session(session_id, reason=reason)
        )
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


# -- autonomous research workflows (Milestone 10) --------------------------------------
def _workflow_components(settings: _Settings) -> dict:  # type: ignore[no-untyped-def]
    """Wire the MCP gateway so delegated work is audited, degraded honestly if unavailable."""

    from enzyme_x.database.session import create_engine_and_sessionmaker
    from enzyme_x.mcp.discovery import registry_for
    from enzyme_x.mcp.executor import ToolExecutor
    from enzyme_x.mcp.policy import AccessContext
    from enzyme_x.mcp.services_workforce import McpToolGateway
    from enzyme_x.workforce.service import WorkforceConfig, WorkforceService

    try:
        registry = registry_for(settings)
        _, factory = create_engine_and_sessionmaker(settings)
        executor = ToolExecutor.from_settings(registry, settings, session_factory=factory)
        access = AccessContext(
            actor="api-workflow",
            role="reviewer",
            authenticated=True,
            scopes=frozenset({"mcp:write", "mcp:network"}),
        )
        gateway = McpToolGateway(executor, access)
        workforce = WorkforceService(
            WorkforceConfig.from_settings(settings), gateway=gateway, registry=registry
        )
    except Exception:  # noqa: BLE001 - the workflow then reports every tool as unavailable
        return {}
    return {"workforce": workforce, "gateway": gateway}


def _workflow_service(db: Session, settings: _Settings):  # type: ignore[no-untyped-def]
    from enzyme_x.workflow.service import ResearchWorkflowService

    return ResearchWorkflowService(db, settings, **_workflow_components(settings))


class ResearchApprovalRequest(BaseModel):
    kind: str
    approver: str
    resume: bool = True


class ResearchResumeRequest(BaseModel):
    approvals: dict[str, str] | None = None
    max_iterations: int | None = None
    run: bool = True


@router.get("/research/workflows")
def research_workflow_catalog(settings: _Settings = Depends(_get_settings_dep)) -> dict:
    from enzyme_x.workflow import catalog

    try:
        return {
            "count": len(catalog.catalog()),
            "default": catalog.default_workflow().key.value,
            "items": [item.model_dump(mode="json") for item in catalog.catalog_view()],
        }
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/workflows/{key}")
def research_workflow_definition(key: str) -> dict:
    from enzyme_x.workflow import catalog

    try:
        return catalog.definition(key).view().model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/workflow")
def research_session_workflow(
    session_id: str,
    iteration: int | None = Query(None, ge=1),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        service = _workflow_service(db, settings)
        return {
            **service.status(session_id),
            "ledger": service.stage_ledger(session_id, iteration=iteration),
        }
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/pause")
def research_pause_session(
    session_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _workflow_service(db, settings).pause(session_id)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/resume")
def research_resume_session(
    session_id: str,
    payload: ResearchResumeRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        request = payload or ResearchResumeRequest()
        return _workflow_service(db, settings).resume(
            session_id,
            approvals=request.approvals,
            max_iterations=request.max_iterations,
            run=request.run,
        )
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/approvals")
def research_record_approval(
    session_id: str,
    payload: ResearchApprovalRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    """Record a named human approval; nothing here approves on the operator's behalf."""

    try:
        service = _workflow_service(db, settings)
        granted = service.grant_approval(session_id, kind=payload.kind, approver=payload.approver)
        out: dict = {"approval": granted, "resumed": payload.resume}
        if payload.resume:
            out["run"] = service.resume(session_id)
        return out
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/dossier")
def research_session_dossier(
    session_id: str,
    iteration: int | None = Query(None, ge=1),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        dossier = _workflow_service(db, settings).dossier(session_id, iteration=iteration)
        return {"verified": dossier.verify(), "dossier": dossier.model_dump(mode="json")}
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/report")
def research_session_report(
    session_id: str,
    include_dossier: bool = Query(True),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _workflow_service(db, settings).report(session_id, include_dossier=include_dossier)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/workflow-comparisons")
def research_workflow_compare(
    session_a: str = Query(...),
    session_b: str = Query(...),
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    try:
        return _workflow_service(db, settings).compare(session_a, session_b)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/gaps")
def research_session_gaps(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).gaps_for(session_id, limit=200)
        return [
            {
                "id": g.id,
                "gap_key": g.gap_key,
                "category": g.category,
                "title": g.title,
                "description": g.description,
                "priority": g.priority,
                "priority_score": g.priority_score,
                "status": g.status,
                "related_target": g.related_target,
                "related_protein_ids": g.related_protein_ids,
            }
            for g in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/questions")
def research_session_questions(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).questions_for(session_id, limit=200)
        return [
            {
                "id": q.id,
                "question": q.question,
                "objective": q.objective,
                "status": q.status,
                "priority": q.priority,
                "priority_score": q.priority_score,
                "gap_id": q.gap_id,
                "search_queries": q.search_queries,
                "result": q.result,
            }
            for q in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/hypotheses")
def research_session_hypotheses(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).hypotheses_for(session_id, limit=200)
        return [
            {
                "id": h.id,
                "statement": h.statement,
                "rationale": h.rationale,
                "status": h.status,
                "confidence": h.confidence,
                "measurable_outcome": h.measurable_outcome,
                "supporting_evidence": h.supporting_evidence,
            }
            for h in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/claims")
def research_session_claims(
    session_id: str,
    status: str | None = Query(None),
    review_status: str | None = Query(None),
    db: Session = Depends(get_db),
) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).claims_for(
            session_id, status=status, review_status=review_status, limit=500
        )
        return [_claim_out(c) for c in rows]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/iterations")
def research_session_iterations(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).iterations_for(session_id)
        return [
            {
                "id": it.id,
                "number": it.number,
                "state": it.state,
                "result": it.result,
                "step_status": it.step_status,
                "scorecard": it.scorecard,
                "synthesis": it.synthesis,
                "indicators_before": it.indicators_before,
                "indicators_after": it.indicators_after,
            }
            for it in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/events")
def research_session_events(
    session_id: str, db: Session = Depends(get_db), limit: int = Query(200, ge=1, le=500)
) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).events_for(session_id, limit=limit)
        return [
            {
                "id": e.id,
                "event_type": e.event_type,
                "state_from": e.state_from,
                "state_to": e.state_to,
                "payload": e.payload,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/decisions")
def research_session_decisions(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).decisions_for(session_id)
        return [
            {
                "id": d.id,
                "decision_type": d.decision_type,
                "rationale": d.rationale,
                "decided_by": d.decided_by,
                "status": d.status,
                "payload": d.payload,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/sessions/{session_id}/proposals")
def research_session_proposals(session_id: str, db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).proposals_for(session_id)
        return [
            {
                "id": p.id,
                "iteration_id": p.iteration_id,
                "target_key": p.target_key,
                "approval_status": p.approval_status,
                "reason": p.reason,
                "added_experiment_ids": p.added_experiment_ids,
                "added_claim_ids": p.added_claim_ids,
                "validation_report": p.validation_report,
            }
            for p in rows
        ]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/claims")
def research_list_claims(
    session_id: str | None = Query(None),
    status: str | None = Query(None),
    review_status: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        rows = ResearchRepository(db).claims_for(
            session_id, status=status, review_status=review_status, limit=limit
        )
        return [_claim_out(c) for c in rows]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/claims/contradictions")
def research_contradictions(db: Session = Depends(get_db)) -> list[dict]:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        return [_claim_out(c) for c in ResearchRepository(db).contradictory_claims(limit=200)]
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/claims/{claim_id}/review")
def research_review_claim(
    claim_id: str, payload: ResearchReviewRequest, db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.research.governance import review_claim

    try:
        review = review_claim(
            db,
            claim_id,
            reviewer=payload.reviewer,
            action=payload.action,
            rationale=payload.rationale,
        )
        return {
            "review_id": review.id,
            "claim_id": claim_id,
            "action": review.action,
            "previous_status": review.previous_status,
            "new_status": review.new_status,
        }
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/claims/{claim_id}/apply")
def research_apply_claim(
    claim_id: str, payload: ResearchApplyRequest | None = None, db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.research.governance import apply_claim

    try:
        actor = payload.actor if payload else "local-reviewer"
        experiment = apply_claim(db, claim_id, actor=actor)
        from enzyme_x.api.schemas import ExperimentOut

        return ExperimentOut.model_validate(experiment).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/claims/{claim_id}/rollback")
def research_rollback_claim(
    claim_id: str, payload: ResearchRollbackRequest | None = None, db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.research.governance import rollback_claim

    try:
        actor = payload.actor if payload else "local-reviewer"
        rationale = payload.rationale if payload else ""
        return rollback_claim(db, claim_id, actor=actor, rationale=rationale)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/sessions/{session_id}/promote-champion")
def research_promote_champion(
    session_id: str,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    from enzyme_x.research.governance import maybe_promote_champion

    try:
        return maybe_promote_champion(db, settings=settings, session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.post("/research/models/{Icecreamd}/promote")
def research_promote_model(
    Icecreamd: str,
    payload: ResearchPromoteRequest | None = None,
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.research.governance import promote_model_manual

    try:
        actor = payload.actor if payload else "local-reviewer"
        model = promote_model_manual(db, Icecreamd, actor=actor)
        return {
            "id": model.id,
            "model_key": model.model_key,
            "target_key": model.target_key,
            "status": model.status,
        }
    except Exception as exc:  # noqa: BLE001
        raise _research_error(exc) from exc


@router.get("/research/agents/prompts")
def research_agent_prompts() -> list[dict]:
    from enzyme_x.research_agents.prompts import list_prompts

    return list_prompts()


@router.get("/research/agents/providers")
def research_agent_providers(settings: _Settings = Depends(_get_settings_dep)) -> dict:
    from enzyme_x.research_agents.providers import ProviderRegistry

    return ProviderRegistry(settings=settings).describe()


@router.get("/research/agents/{role}/prompt")
def research_agent_prompt(role: str) -> dict:
    from enzyme_x.research_agents.prompts import load_prompt

    try:
        text, version = load_prompt(role)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"role": role, "version": version, "prompt": text}


# -- knowledge graph / dashboard / active learning / evidence (Phase 5+6) -------------
def _graph_error(exc: Exception) -> HTTPException:
    return _research_error(exc)


class GraphSyncRequest(BaseModel):
    mode: str = "incremental"


class RecommendRequest(BaseModel):
    target_key: str | None = None
    strategy: str = "combined"
    batch_size: int = 10
    weights: dict[str, float] | None = None
    diversity_penalty: float = 0.15
    similarity_threshold: float = 0.7
    substrate_abbreviation: str | None = None
    enzyme_family: str | None = None
    use_predictions: bool = True
    auto_simulate: bool = True
    # Null uses the runtime default (execution off).  False explicitly queues;
    # true opts into immediate execution.
    execute_simulations: bool | None = None
    simulation_engine: str | None = None
    simulation_num_samples: int | None = PydField(default=None, ge=1, le=100_000)
    simulation_dry_run: bool = False
    dry_run: bool | None = None  # short API alias for simulation_dry_run
    simulation_max_candidates: int | None = PydField(default=None, ge=0)
    simulation_max_estimated_seconds: float | None = PydField(default=None, ge=0)
    simulation_max_cost_units: float | None = PydField(default=None, ge=0)


class CandidateReviewRequest(BaseModel):
    action: str
    reviewer: str = "local-reviewer"
    note: str = ""


class EvidenceImportCreate(BaseModel):
    source_name: str
    filename: str
    content_base64: str
    source_url: str | None = None
    license: str | None = None
    doi: str | None = None
    dataset_version: str | None = None
    schema_mapping: dict[str, str] | None = None


class EvidenceRecordReviewRequest(BaseModel):
    action: str
    reviewer: str = "local-reviewer"
    note: str = ""


class EvidencePromoteRequest(BaseModel):
    actor: str = "evidence_import"
    rebuild: bool = False


@router.get("/graph/overview")
def graph_overview(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.analytics import graph_statistics

    try:
        return graph_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/statistics")
def graph_statistics_endpoint(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.analytics import graph_statistics

    try:
        return graph_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/quality")
def graph_quality(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.builder import validate_graph

    try:
        return validate_graph(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/graph/synchronize")
def graph_synchronize(
    payload: GraphSyncRequest | None = None, db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.knowledge_graph.builder import sync_graph

    try:
        mode = payload.mode if payload else "incremental"
        if mode not in {"incremental", "full"}:
            raise HTTPException(status_code=400, detail=f"unsupported sync mode {mode!r}")
        return sync_graph(db, mode=mode)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/nodes")
def graph_list_nodes(
    entity_type: str | None = Query(None),
    search: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict:
    from enzyme_x.knowledge_graph.query import search_nodes

    try:
        return search_nodes(db, entity_type=entity_type, search=search, limit=limit, offset=offset)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/nodes/{node_id}")
def graph_get_node(node_id: str, db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.query import get_node

    try:
        return get_node(db, node_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/nodes/{node_id}/neighbors")
def graph_neighbors(
    node_id: str,
    relationship_type: str | None = Query(None),
    direction: str = Query("both"),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    from enzyme_x.knowledge_graph.query import neighbors

    try:
        return neighbors(
            db, node_id, relationship_type=relationship_type, direction=direction, limit=limit
        )
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/edges")
def graph_list_edges(
    relationship_type: str | None = Query(None),
    source_node: str | None = Query(None),
    target_node: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict:
    from enzyme_x.knowledge_graph.query import list_edges

    try:
        return list_edges(
            db,
            relationship_type=relationship_type,
            source_node=source_node,
            target_node=target_node,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/paths")
def graph_paths(
    source: str = Query(...),
    target: str = Query(...),
    max_depth: int = Query(4, ge=1, le=4),
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.knowledge_graph.query import find_path

    try:
        return find_path(db, source, target, max_depth=max_depth)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/graph/subgraph")
def graph_subgraph_endpoint(
    center: str = Query(...),
    depth: int = Query(1, ge=0, le=4),
    entity_type: str | None = Query(None),
    relationship_type: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
) -> dict:
    from enzyme_x.knowledge_graph.query import subgraph

    try:
        return subgraph(
            db,
            center,
            depth=depth,
            entity_types=[entity_type] if entity_type else None,
            relationship_types=[relationship_type] if relationship_type else None,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/overview")
def dashboard_overview(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import overview

    try:
        return overview(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/dataset-coverage")
def dashboard_dataset_coverage(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import dataset_coverage

    try:
        return dataset_coverage(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/protein-statistics")
def dashboard_protein_statistics(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import protein_statistics

    try:
        return protein_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/publication-statistics")
def dashboard_publication_statistics(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import publication_statistics

    try:
        return publication_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/prediction-statistics")
def dashboard_prediction_statistics(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import prediction_statistics

    try:
        return prediction_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/dashboard/research-statistics")
def dashboard_research_statistics(db: Session = Depends(get_db)) -> dict:
    from enzyme_x.knowledge_graph.dashboard import research_statistics

    try:
        return research_statistics(db)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/active-learning/candidates")
def al_list_candidates(
    run_id: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
) -> list[dict] | dict:
    from enzyme_x.database.repositories import IntelligenceRepository

    try:
        repo = IntelligenceRepository(db)
        if run_id is None:
            runs = repo.list_runs(limit=1)
            if not runs:
                return {"items": [], "run_id": None}
            run_id = runs[0].id
        rows = repo.candidates_for_run(run_id, limit=limit)
        return {
            "run_id": run_id,
            "items": [
                {
                    "id": c.id,
                    "protein_id": c.protein_id,
                    "rank": c.rank,
                    "selected": bool(c.selected),
                    "prediction": c.prediction,
                    "uncertainty": c.uncertainty,
                    "domain_status": c.domain_status,
                    "components": c.components,
                    "rationale": c.rationale,
                    "evidence_status": c.evidence_status,
                    "review_status": c.review_status,
                    "graph_context": c.graph_context,
                    "computation": (c.graph_context or {}).get("candidate_computation"),
                }
                for c in rows
            ],
        }
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/active-learning/recommend")
def al_recommend(
    payload: RecommendRequest,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    from enzyme_x.active_learning.service import recommend, run_summary

    try:
        run = recommend(
            db,
            settings,
            target_key=payload.target_key,
            strategy=payload.strategy,
            batch_size=payload.batch_size,
            weights=payload.weights,
            diversity_penalty=payload.diversity_penalty,
            similarity_threshold=payload.similarity_threshold,
            substrate_abbreviation=payload.substrate_abbreviation,
            enzyme_family=payload.enzyme_family,
            use_predictions=payload.use_predictions,
            auto_simulate=payload.auto_simulate,
            execute_simulations=payload.execute_simulations,
            simulation_engine=payload.simulation_engine,
            simulation_num_samples=payload.simulation_num_samples,
            simulation_dry_run=(
                payload.simulation_dry_run if payload.dry_run is None else payload.dry_run
            ),
            simulation_max_candidates=payload.simulation_max_candidates,
            simulation_max_estimated_seconds=payload.simulation_max_estimated_seconds,
            simulation_max_cost_units=payload.simulation_max_cost_units,
        )
        return run_summary(db, run.id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/active-learning/recommendations")
def al_list_recommendations(
    db: Session = Depends(get_db), limit: int = Query(50, ge=1, le=200)
) -> list[dict]:
    from enzyme_x.database.repositories import IntelligenceRepository

    try:
        return [
            {
                "id": r.id,
                "target_key": r.target_key,
                "strategy": r.strategy,
                "candidate_count": r.candidate_count,
                "selected_count": r.selected_count,
                "result_checksum": r.result_checksum,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in IntelligenceRepository(db).list_runs(limit=limit)
        ]
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/active-learning/recommendations/{run_id}")
def al_get_recommendation(run_id: str, db: Session = Depends(get_db)) -> dict:
    from enzyme_x.active_learning.service import run_summary

    try:
        return run_summary(db, run_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/active-learning/recommendations/{run_id}/candidates/{candidate_id}/review")
def al_review_candidate(
    run_id: str, candidate_id: str, payload: CandidateReviewRequest, db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.active_learning.service import review_candidate

    try:
        review = review_candidate(
            db, candidate_id, action=payload.action, reviewer=payload.reviewer, note=payload.note
        )
        return {"review_id": review.id, "candidate_id": candidate_id, "action": review.action}
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/active-learning/simulations")
def al_create_simulation(
    payload: RecommendRequest | None = None,
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.active_learning.simulation import run_simulation

    try:
        target = payload.target_key if payload and payload.target_key else "tpa_release"
        return run_simulation(db, target_key=target)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/active-learning/simulations")
def al_list_simulations(db: Session = Depends(get_db)) -> dict:
    return {
        "note": (
            "Simulations are computed on demand and not persisted as runs; "
            "POST /active-learning/simulations executes one."
        ),
        "available_strategies": ["random", "uncertainty", "diversity", "combined"],
    }


@router.post("/evidence/imports", status_code=201)
def evidence_create_import(
    payload: EvidenceImportCreate,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    import base64

    from enzyme_x.evidence_integration.service import create_import

    try:
        raw = base64.b64decode(payload.content_base64)
        row = create_import(
            db,
            settings=settings,
            filename=payload.filename,
            raw=raw,
            source_name=payload.source_name,
            source_url=payload.source_url,
            license=payload.license,
            doi=payload.doi,
            dataset_version=payload.dataset_version,
            explicit_mapping=payload.schema_mapping,
        )
        return _import_out(row)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


def _import_out(row) -> dict:  # type: ignore[no-untyped-def]
    return {
        "id": row.id,
        "source_name": row.source_name,
        "source_url": row.source_url,
        "original_filename": row.original_filename,
        "doi": row.doi,
        "dataset_version": row.dataset_version,
        "license": row.license,
        "file_checksum": row.file_checksum,
        "format": row.format,
        "status": row.status,
        "schema_mapping": row.schema_mapping,
        "detected_fields": row.detected_fields,
        "report": row.report,
        "uploaded_at": row.uploaded_at.isoformat() if row.uploaded_at else None,
    }


def _record_out(record) -> dict:  # type: ignore[no-untyped-def]
    return {
        "id": record.id,
        "row_number": record.row_number,
        "raw": record.raw,
        "mapped": record.mapped,
        "protein_id": record.protein_id,
        "substrate_id": record.substrate_id,
        "publication_id": record.publication_id,
        "status": record.status,
        "issues": record.issues,
        "experiment_id": record.experiment_id,
        "review_note": record.review_note,
    }


@router.get("/evidence/imports/{import_id}")
def evidence_get_import(import_id: str, db: Session = Depends(get_db)) -> dict:
    from enzyme_x.database.repositories import IntelligenceRepository

    try:
        row = IntelligenceRepository(db).get_import(import_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"evidence_import not found: {import_id!r}")
        records = IntelligenceRepository(db).import_records(import_id, limit=1000)
        return {**_import_out(row), "records": [_record_out(r) for r in records]}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/evidence/imports/{import_id}/validate")
def evidence_validate_import(import_id: str, db: Session = Depends(get_db)) -> dict:
    from enzyme_x.evidence_integration.service import validate_import

    try:
        return validate_import(db, import_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/evidence/imports/{import_id}/records/{record_id}/review")
def evidence_review_record(
    import_id: str,
    record_id: str,
    payload: EvidenceRecordReviewRequest,
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.evidence_integration.service import review_record

    try:
        record = review_record(
            db, record_id, action=payload.action, reviewer=payload.reviewer, note=payload.note
        )
        return _record_out(record)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/evidence/imports/{import_id}/review")
def evidence_review_import(
    import_id: str, payload: EvidenceRecordReviewRequest, db: Session = Depends(get_db)
) -> dict:
    """Apply one review action to all pending-review records in the import."""
    from enzyme_x.database.repositories import IntelligenceRepository
    from enzyme_x.evidence_integration.service import review_record

    try:
        repo = IntelligenceRepository(db)
        reviewed = 0
        for record in repo.import_records(import_id, limit=10000):
            if record.status in {"pending_review", "contradictory"}:
                review_record(
                    db,
                    record.id,
                    action=payload.action,
                    reviewer=payload.reviewer,
                    note=payload.note,
                )
                reviewed += 1
        return {"import_id": import_id, "reviewed": reviewed, "action": payload.action}
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/evidence/imports/{import_id}/promote")
def evidence_promote_import(
    import_id: str,
    payload: EvidencePromoteRequest | None = None,
    db: Session = Depends(get_db),
    settings: _Settings = Depends(_get_settings_dep),
) -> dict:
    from enzyme_x.evidence_integration.service import promote_import

    try:
        actor = payload.actor if payload else "evidence_import"
        rebuild = payload.rebuild if payload else False
        return promote_import(db, import_id, settings=settings, actor=actor, rebuild=rebuild)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/datasets/versions")
def datasets_versions(db: Session = Depends(get_db), limit: int = Query(100, ge=1, le=500)) -> dict:
    from enzyme_x.database.repositories import IntelligenceRepository, PredictionRepository

    try:
        pred = PredictionRepository(db)
        changes = IntelligenceRepository(db).version_changes(limit=limit)
        return {
            "datasets": [
                {
                    "id": d.id,
                    "target_key": d.target_key,
                    "version": d.version,
                    "status": d.status,
                    "observations": d.observation_count,
                    "proteins": d.protein_count,
                    "publications": d.publication_count,
                    "artifact_checksum": d.artifact_checksum,
                }
                for d in pred.list_datasets(limit=limit)
            ],
            "changes": [
                {
                    "id": c.id,
                    "target_key": c.target_key,
                    "previous_dataset_id": c.previous_dataset_id,
                    "new_dataset_id": c.new_dataset_id,
                    "added_experiment_ids": c.added_experiment_ids,
                    "approval_status": c.approval_status,
                }
                for c in changes
            ],
        }
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/datasets/versions/{dataset_id}/diff")
def datasets_version_diff(
    dataset_id: str, against: str = Query(...), db: Session = Depends(get_db)
) -> dict:
    from enzyme_x.evidence_integration.service import diff_dataset_versions

    try:
        return diff_dataset_versions(db, against, dataset_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


# -- Sprint 6: active-learning strategies/benchmarks + research iterations ----


class BenchmarkRequest(BaseModel):
    target_key: str = "tpa_release"
    strategies: list[str] | None = None
    seeds: list[int] | None = None
    rounds: int = 4
    batch_size: int = 3


class CompareIterationsRequest(BaseModel):
    iteration_a_id: str
    iteration_b_id: str


@router.get("/active-learning/strategies")
def al_list_strategies() -> dict:
    """Acquisition strategy catalogue with scientific guardrails (§5)."""
    return {
        "strategies": [
            {"key": "random", "role": "baseline (always reported)"},
            {"key": "uncertainty", "role": "validated predictive uncertainty; OOD discounted"},
            {"key": "diversity", "role": "sequence-distance greedy (MMR-style)"},
            {"key": "committee", "role": "cross-family disagreement (family-collapsed)"},
            {"key": "knowledge_gap", "role": "evidence scarcity/conflict/missingness signals"},
            {
                "key": "expected_improvement",
                "role": "per-endpoint EI vs best *experimental* value; endpoints never pooled",
            },
            {"key": "cost_aware", "role": "informativeness per computational cost unit"},
            {"key": "combined", "role": "legacy Enzyme-X weighted components + diversity"},
            {"key": "pareto", "role": "non-dominated fronts; trade-offs inspectable"},
            {"key": "gap_driven", "role": "production knowledge-gap relevance"},
            {"key": "cluster", "role": "scarce-cluster representatives first"},
        ],
        "note": (
            "Acquisition prioritises informative measurements. "
            "High uncertainty is never predicted activity."
        ),
    }


@router.get("/active-learning/benchmarks")
def al_list_benchmarks(
    target_key: str | None = Query(None),
    strategy: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
) -> dict:
    from enzyme_x.active_learning.benchmark import list_evaluations

    try:
        return {
            "items": list_evaluations(db, target_key=target_key, strategy=strategy, limit=limit)
        }
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/active-learning/benchmarks")
def al_run_benchmark(
    payload: BenchmarkRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Run + persist the retrospective multi-seed benchmark (bounded)."""
    from enzyme_x.active_learning.benchmark import run_and_persist_benchmark
    from enzyme_x.active_learning.simulator import STRATEGIES

    strategies = tuple(payload.strategies) if payload.strategies else STRATEGIES
    seeds = tuple(payload.seeds) if payload.seeds else (42, 43, 44)
    try:
        return run_and_persist_benchmark(
            db,
            target_key=payload.target_key,
            strategies=strategies,
            seeds=seeds,
            rounds=payload.rounds,
            batch_size=payload.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/research/iterations")
def research_list_iterations(
    session_id: str | None = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.database.research_models import ResearchIteration

    try:
        query = db.query(ResearchIteration).order_by(ResearchIteration.created_at.desc())
        if session_id:
            query = query.filter(ResearchIteration.session_id == session_id)
        items = [
            {
                "id": it.id,
                "session_id": it.session_id,
                "number": it.number,
                "state": it.state,
                "result": it.result,
            }
            for it in query.limit(200).all()
        ]
        return {"items": items}
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/research/iterations/{iteration_id}")
def research_get_iteration(iteration_id: str, db: Session = Depends(get_db)) -> dict:
    from enzyme_x.research.iterations import IterationManager

    try:
        return IterationManager(db).export_iteration(iteration_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/research/tasks")
def research_list_tasks(
    session_id: str | None = Query(None),
    status: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
) -> dict:
    from enzyme_x.database.research_models import ResearchTask

    try:
        query = db.query(ResearchTask).order_by(ResearchTask.created_at.desc())
        if session_id:
            query = query.filter(ResearchTask.session_id == session_id)
        if status:
            query = query.filter(ResearchTask.status == status)
        return {
            "items": [
                {
                    "id": t.id,
                    "session_id": t.session_id,
                    "iteration_id": t.iteration_id,
                    "agent_role": t.agent_role,
                    "task_type": t.task_type,
                    "status": t.status,
                    "error": t.error,
                }
                for t in query.limit(limit).all()
            ]
        }
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/research/gaps")
def research_list_gaps(
    session_id: str | None = Query(None),
    status: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(200, ge=1, le=500),
) -> dict:
    from enzyme_x.database.repositories import ResearchRepository

    try:
        gaps = ResearchRepository(db).gaps_for(session_id=session_id, status=status, limit=limit)
        return {
            "items": [
                {
                    "id": g.id,
                    "gap_key": g.gap_key,
                    "category": g.category,
                    "title": g.title,
                    "priority": g.priority,
                    "priority_score": g.priority_score,
                    "status": g.status,
                    "related_target": g.related_target,
                }
                for g in gaps
            ]
        }
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.get("/research/comparisons")
def research_list_comparisons(
    session_id: str | None = Query(None),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
) -> dict:
    from enzyme_x.research.comparison import list_comparisons

    try:
        return {"items": list_comparisons(db, session_id=session_id, limit=limit)}
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc


@router.post("/research/comparisons")
def research_create_comparison(
    payload: CompareIterationsRequest,
    db: Session = Depends(get_db),
) -> dict:
    from enzyme_x.research.comparison import compare_iterations

    try:
        return compare_iterations(db, payload.iteration_a_id, payload.iteration_b_id)
    except Exception as exc:  # noqa: BLE001
        raise _graph_error(exc) from exc
