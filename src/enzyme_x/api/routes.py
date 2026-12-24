"""Versioned REST routes for Enzyme-X.

Read-focused Phase 1 API: validated response schemas, pagination, filters,
database-session dependency injection. No arbitrary queries are exposed.
One mutation is provided: evidence review (accept/reject/clarify), which is
the human-verification step of the extraction pipeline.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from pydantic import Field as PydField
from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.api.dependencies import get_db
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
