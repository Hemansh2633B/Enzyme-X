"""Staging extracted claims: the only write path, and what it refuses to write."""

from __future__ import annotations

import pytest
from literature_support import DOI, JATS_XML, PMCID, FakeProvider, provider_set
from sqlalchemy import func, select

from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.literature_models import LiteratureEvidenceSpan
from enzyme_x.database.models import Experiment
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.literature.dedup import dedupe_hits
from enzyme_x.literature.errors import LiteratureError
from enzyme_x.literature.extraction import extract_claims
from enzyme_x.literature.fulltext import parse_jats
from enzyme_x.literature.records import ProviderHit, WorkIdentifiers, WorkState
from enzyme_x.literature.service import LiteratureService
from enzyme_x.literature.staging import claim_evidence_spans, stage_candidates
from enzyme_x.services.ingestion import IngestionService


@pytest.fixture()
def document():
    return parse_jats(JATS_XML, pmcid=PMCID, doi=DOI, work_id="work:doi:10.1038_x")


@pytest.fixture()
def stored_publication(db):
    record = PublicationRecord(
        source="crossref",
        source_id=DOI,
        doi=DOI,
        pmid="32269349",
        pmcid=PMCID,
        title="An engineered PET depolymerase",
        publication_year=2020,
    )
    publication, _created = IngestionService(db).upsert_publication(record, commit=True)
    return publication


def _work(*, retracted: bool = False):
    states = [WorkState.RETRACTION] if retracted else [WorkState.PEER_REVIEWED]
    hit = ProviderHit(
        provider="crossref",
        provider_id=DOI,
        identifiers=WorkIdentifiers(doi=DOI, pmid="32269349", pmcid=PMCID),
        title="An engineered PET depolymerase",
        year=2020,
        states=states,
    )
    return dedupe_hits([hit])[0]


def test_claim_and_evidence_span_are_staged_together(
    db, egir_session, stored_publication, document
):
    result = extract_claims(document, max_claims=6)
    staged = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(),
        publication=stored_publication,
        document=document,
        version="crossref:10.1038/s41586-020-2149-4",
        source_provider="crossref",
    )

    assert staged.staged, staged.rejected
    assert staged.publication_id == stored_publication.id
    claims = db.scalars(select(CandidateClaim)).all()
    spans = db.scalars(select(LiteratureEvidenceSpan)).all()
    assert len(claims) == len(staged.staged)
    assert len(spans) == len(staged.staged)
    # Staging never creates a measurement row.
    assert db.scalar(select(func.count()).select_from(Experiment)) == 0

    for claim in claims:
        assert claim.session_id == egir_session.id
        assert claim.publication_id == stored_publication.id
        assert claim.status in {
            "insufficient_information",
            "verified",
            "rejected",
            "contradictory",
            "discovered",
        }
        assert claim.review_status == "pending"
        contract = (claim.verification or {}).get("evidence_contract")
        assert contract is not None
        assert contract["work_id"] == _work().work_id
        assert contract["publication_version"] == "crossref:10.1038/s41586-020-2149-4"
        assert contract["doi"] == DOI
        assert contract["span_status"] == "verified"
        assert contract["source_checksum"] == document.source_checksum
        assert contract["reviewer_status"] == "pending"
        assert contract["verification"]["eligibility"]["review_required"] is True


def test_evidence_contract_keeps_reported_and_normalised_units_apart(
    db, egir_session, stored_publication, document
):
    result = extract_claims(document, max_claims=6)
    staged = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(),
        publication=stored_publication,
        document=document,
        version="crossref:10.1038/s41586-020-2149-4",
    )
    claim_id = staged.staged[0].claim_id
    spans = claim_evidence_spans(db, claim_id)

    assert len(spans) == 1
    span = spans[0]
    assert span["quote"]
    assert span["xpath"].startswith("/article/")
    assert span["section"]
    assert span["source_checksum"] == document.source_checksum
    assert span["quote_checksum"]
    assert span["reviewer_status"] == "pending"
    assert span["extraction_method"] == "deterministic"
    assert span["protein_mapping_status"] in {"unmapped", "mentioned_only", "mapped_by_accession"}
    numeric = [item for item in spans if item["reported_value"] is not None][0]
    assert numeric["reported_unit"]
    assert numeric["normalized_value"] is not None
    assert numeric["unit_status"] == "normalised"


def test_restaging_the_same_claims_only_counts_duplicates(
    db, egir_session, stored_publication, document
):
    result = extract_claims(document, max_claims=4)
    first = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(),
        publication=stored_publication,
        document=document,
    )
    second = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(),
        publication=stored_publication,
        document=document,
    )

    assert len(first.staged) == len(result.claims)
    assert second.staged == []
    assert second.duplicates == len(result.claims)
    assert db.scalar(select(func.count()).select_from(CandidateClaim)) == len(result.claims)


def test_unverifiable_span_is_rejected_not_staged(db, egir_session, stored_publication, document):
    result = extract_claims(document, max_claims=2)
    tampered = result.claims[0].model_copy(deep=True)
    tampered.span.status = "mismatch"
    tampered.span.match = "mismatch"

    staged = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=[tampered],
        work=_work(),
        publication=stored_publication,
        document=document,
    )

    assert staged.staged == []
    assert staged.rejected[0].reason == "evidence_span_mismatch"
    assert db.scalar(select(func.count()).select_from(CandidateClaim)) == 0


def test_retracted_source_is_refused(db, egir_session, stored_publication, document):
    result = extract_claims(document, max_claims=3)
    staged = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(retracted=True),
        publication=stored_publication,
        document=document,
    )
    assert staged.staged == []
    assert {item.reason for item in staged.rejected} == {"retracted_source"}
    assert db.scalar(select(func.count()).select_from(CandidateClaim)) == 0


def test_missing_stored_publication_is_reported(db, egir_session, document):
    result = extract_claims(document, max_claims=2)
    staged = stage_candidates(
        db,
        session_id=egir_session.id,
        candidates=result.claims,
        work=_work(),
        publication=None,
        document=document,
    )
    assert staged.publication_id is None
    assert any("no stored publication" in warning for warning in staged.warnings)
    assert staged.staged  # traceable, but verification cannot pass
    assert all(item.status != "verified" for item in staged.staged)


def test_staging_requires_a_session(db, document):
    from enzyme_x.literature.errors import StagingError

    with pytest.raises(StagingError):
        stage_candidates(
            db,
            session_id="",
            candidates=extract_claims(document, max_claims=1).claims,
            work=_work(),
            document=document,
        )


def test_service_blocks_extraction_for_retracted_works(document):
    hit = ProviderHit(
        provider="crossref",
        provider_id=DOI,
        identifiers=WorkIdentifiers(doi=DOI, pmcid=PMCID),
        title="Retracted paper",
        year=2021,
        states=[WorkState.RETRACTION],
    )
    service = LiteratureService(providers=provider_set(FakeProvider("crossref", [hit])))
    with pytest.raises(LiteratureError) as excinfo:
        service.extract_claim_candidates(DOI)
    assert excinfo.value.code == "retracted_source"
