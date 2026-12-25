"""Versioned REST routes for Enzyme-X.

Read-focused Phase 1 API: validated response schemas, pagination, filters,
database-session dependency injection. No arbitrary queries are exposed.
One mutation is provided: evidence review (accept/reject/clarify), which is
the human-verification step of the extraction pipeline.
"""

from __future__ import annotations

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
from enzyme_x.core.exceptions import NotFoundError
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


def _not_found(exc: NotFoundError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    from enzyme_x import __version__

    try:
        db.execute(select(1))
        database = "ok"
    except Exception:  # noqa: BLE001
        database = "unavailable"
    return HealthResponse(status="ok", version=__version__, database=database)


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


class TrainRequest(BaseModel):
    target_key: str
    dataset_id: str | None = None
    dataset_version: int | None = None
    model_keys: list[str] | None = None
    feature_config_ids: list[str] | None = None
    split_strategy: str = "sequence_cluster"
    target_transform: str = "identity"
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
    try:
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
