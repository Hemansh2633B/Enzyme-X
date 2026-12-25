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
