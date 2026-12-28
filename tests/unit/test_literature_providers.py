"""Offline tests for every literature provider adapter.

Each provider is exercised against a fixture transcribed from its official
response shape: Crossref ``/works``, OpenAlex ``/works``, PubMed
``esearch``/``esummary``/``efetch``, Unpaywall ``/v2/{doi}`` and Semantic Scholar
``/paper/search``. The Europe PMC adapter re-uses the existing
``enzyme_x.sources.europe_pmc`` client, so the test covers the mapping from its
``PublicationRecord`` into a provider hit.

The optional providers must refuse to appear without their credentials: a test
that only checks "it works when configured" would hide the more important case.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
from literature_support import (
    CROSSREF_SEARCH,
    CROSSREF_WORK_ITEM,
    DOI,
    OPENALEX_SEARCH,
    OPENALEX_WORK_ITEM,
    PMCID,
    PMID,
    PUBMED_EFETCH_XML,
    PUBMED_ESEARCH,
    PUBMED_ESUMMARY,
    PUBMED_RETRACTED_XML,
    SEMANTIC_SCHOLAR_SEARCH,
    UNPAYWALL_DOI,
    literature_settings,
    mock_transport,
)

from enzyme_x.core.enums import PublicationType
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.literature.providers.base import hit_from_publication_record
from enzyme_x.literature.providers.crossref import CrossrefProvider
from enzyme_x.literature.providers.europepmc import EuropePMCProvider
from enzyme_x.literature.providers.openalex import OpenAlexProvider
from enzyme_x.literature.providers.pubmed import PubMedProvider
from enzyme_x.literature.providers.registry import build_providers
from enzyme_x.literature.providers.semantic_scholar import SemanticScholarProvider
from enzyme_x.literature.providers.unpaywall import UnpaywallProvider
from enzyme_x.literature.query import plan_query
from enzyme_x.literature.records import WorkIdentifiers, WorkState


def _query(text: str = "PETase degradation enzyme:PETase"):
    return plan_query(text)


# -- Crossref ----------------------------------------------------------------


async def test_crossref_search_normalises_metadata_and_relations():
    transport = mock_transport({"=/works": CROSSREF_SEARCH})
    provider = CrossrefProvider(settings=literature_settings(), transport=transport)
    try:
        hits = await provider.search(_query(), limit=5)
    finally:
        await provider.close()

    assert len(hits) == 1
    hit = hits[0]
    assert hit.provider == "crossref"
    assert hit.identifiers.doi == DOI
    assert hit.authors == ["V. Tournier", "C. M. Topham"]
    assert hit.journal == "Nature"
    assert hit.year == 2020
    assert hit.dates.published is not None and hit.dates.published.year == 2020
    assert hit.citation_count == 1500
    assert hit.reference_count == 41
    assert "creativecommons.org/licenses/by" in (hit.license or "")
    # A correction exists: reported as a state, never as a silent overwrite.
    assert WorkState.CORRECTION in hit.states
    assert WorkState.PEER_REVIEWED in hit.states
    assert [ref.doi for ref in hit.references] == ["10.1000/ref-one", "10.1000/ref-two"]
    assert hit.payload_checksum


async def test_crossref_get_and_references():
    transport = mock_transport(
        {"=/works": CROSSREF_SEARCH, "/works/": {"status": "ok", "message": CROSSREF_WORK_ITEM}}
    )
    provider = CrossrefProvider(settings=literature_settings(), transport=transport)
    try:
        hit = await provider.get(WorkIdentifiers(doi=DOI))
        references = await provider.references(hit)
    finally:
        await provider.close()
    assert hit is not None and hit.title.startswith("An engineered PET")
    assert [ref.doi for ref in references] == ["10.1000/ref-one", "10.1000/ref-two"]
    # Crossref does not publish cited-by counts: the adapter must not pretend it does.
    assert provider.capabilities.citations is False


# -- OpenAlex ----------------------------------------------------------------


async def test_openalex_reconstructs_abstract_and_ids():
    transport = mock_transport({"=/works": OPENALEX_SEARCH})
    provider = OpenAlexProvider(settings=literature_settings(), transport=transport)
    try:
        hits = await provider.search(_query(), limit=5)
    finally:
        await provider.close()

    hit = hits[0]
    assert hit.abstract == "We engineered a PET hydrolase for depolymerisation"
    assert hit.identifiers.pmcid == PMCID
    assert hit.identifiers.pmid == PMID
    assert hit.identifiers.openalex_id == "W3012345678"
    assert hit.citation_count == 1600
    assert hit.is_open_access is True
    assert {route.kind for route in hit.full_text_routes} == {"pdf"}
    assert hit.references[0].openalex_id == "W2023456789"


async def test_openalex_citations_endpoint_is_declared_and_parsed():
    transport = mock_transport({"=/works": {"results": [OPENALEX_WORK_ITEM]}})
    provider = OpenAlexProvider(settings=literature_settings(), transport=transport)
    try:
        citations = await provider.citations(WorkIdentifiers(openalex_id="W3012345678", doi=DOI))
    finally:
        await provider.close()
    assert provider.capabilities.citations is True
    assert [item.openalex_id for item in citations] == ["W3012345678"]


# -- PubMed ------------------------------------------------------------------


async def test_pubmed_search_uses_esearch_then_esummary():
    transport = mock_transport({"esearch.fcgi": PUBMED_ESEARCH, "esummary.fcgi": PUBMED_ESUMMARY})
    provider = PubMedProvider(settings=literature_settings(), transport=transport)
    try:
        hits = await provider.search(_query(), limit=5)
    finally:
        await provider.close()

    hit = hits[0]
    assert hit.provider == "pubmed"
    assert hit.identifiers.pmid == PMID
    assert hit.identifiers.pmcid == PMCID
    assert hit.identifiers.doi == DOI
    assert hit.authors == ["Tournier V", "Topham CM"]
    assert WorkState.PEER_REVIEWED in hit.states


async def test_pubmed_efetch_supplies_abstract_references_and_retraction_state():
    transport = mock_transport({"efetch.fcgi": PUBMED_EFETCH_XML})
    provider = PubMedProvider(settings=literature_settings(), transport=transport)
    try:
        hit = await provider.get(WorkIdentifiers(pmid=PMID))
    finally:
        await provider.close()

    assert hit is not None
    assert hit.abstract and "PET hydrolase" in hit.abstract
    assert [ref.doi for ref in hit.references] == ["10.1000/ref-one"]
    # PubMed has no cited-by endpoint.
    assert provider.capabilities.citations is False


async def test_pubmed_retraction_is_read_from_comments_corrections():
    transport = mock_transport({"efetch.fcgi": PUBMED_RETRACTED_XML})
    provider = PubMedProvider(settings=literature_settings(), transport=transport)
    try:
        hit = await provider.get(WorkIdentifiers(pmid="11111111"))
    finally:
        await provider.close()
    assert hit is not None
    assert WorkState.RETRACTION in hit.states


async def test_pubmed_reports_server_errors_instead_of_guessing():
    transport = mock_transport({"esearch.fcgi": httpx.Response(503, text="down")})
    provider = PubMedProvider(settings=literature_settings(retry_count=0), transport=transport)
    try:
        with pytest.raises(Exception):
            await provider.search(_query(), limit=3)
    finally:
        await provider.close()


async def test_pubmed_refuses_xml_with_entities():
    hostile = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE PubmedArticleSet [<!ENTITY boom "boom">]>'
        "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID>"
        "<Article><ArticleTitle>&boom;</ArticleTitle></Article></MedlineCitation>"
        "</PubmedArticle></PubmedArticleSet>"
    )
    transport = mock_transport({"efetch.fcgi": httpx.Response(200, text=hostile)})
    provider = PubMedProvider(settings=literature_settings(), transport=transport)
    try:
        with pytest.raises(SourceResponseError) as excinfo:
            await provider.get(WorkIdentifiers(pmid=PMID))
    finally:
        await provider.close()
    assert "refused" in str(excinfo.value).lower()

    transport = mock_transport({"efetch.fcgi": httpx.Response(200, text=hostile)})
    provider = PubMedProvider(settings=literature_settings(), transport=transport)
    try:
        assert await provider.references(WorkIdentifiers(pmid=PMID)) == []
    finally:
        await provider.close()


# -- Europe PMC mapping ------------------------------------------------------


def test_europepmc_record_mapping_keeps_open_access_routing_honest():
    payload = {
        "source": "MED",
        "id": PMID,
        "pmcid": PMCID,
        "doi": DOI,
        "title": "An engineered PET depolymerase",
        "abstractText": "We engineered a PET hydrolase.",
        "isOpenAccess": "Y",
        "inEPMC": "Y",
        "pubTypeList": {"pubType": ["Journal Article", "Retraction of Publication"]},
        "commentCorrectionList": {"commentCorrection": [{"type": "Retraction In", "id": "1234"}]},
    }
    record = PublicationRecord(
        doi=DOI,
        pmid=PMID,
        pmcid=PMCID,
        title=payload["title"],
        abstract=payload["abstractText"],
        is_open_access=True,
        publication_type=PublicationType.JOURNAL_ARTICLE,
        raw_payload=payload,
        source="europepmc",
        source_id=PMID,
        retrieved_at=datetime.now(UTC),
    )
    hit = hit_from_publication_record(record, provider="europe_pmc")
    assert hit.provider == "europe_pmc"
    assert WorkState.RETRACTION in hit.states
    assert WorkState.PEER_REVIEWED in hit.states
    assert any(route.kind == "jats_xml" for route in hit.full_text_routes)


def test_europepmc_never_advertises_full_text_for_closed_access():
    record = PublicationRecord(
        doi=DOI,
        pmid=PMID,
        title="Closed access paper",
        is_open_access=False,
        full_text_url=None,
        source="europepmc",
        source_id=PMID,
    )
    hit = hit_from_publication_record(record, provider="europe_pmc")
    assert hit.full_text_routes == []


async def test_europepmc_provider_declares_capabilities_it_really_has():
    provider = EuropePMCProvider(settings=literature_settings())
    try:
        assert provider.capabilities.search
        assert provider.capabilities.full_text
        assert provider.capabilities.citations
        assert provider.capabilities.references
    finally:
        await provider.close()


# -- optional providers ------------------------------------------------------


async def test_unpaywall_reports_open_access_routes_only_when_configured():
    transport = mock_transport({"/v2/": UNPAYWALL_DOI})
    provider = UnpaywallProvider(
        settings=literature_settings(unpaywall_email="oa@example.org"), transport=transport
    )
    try:
        hit = await provider.get(WorkIdentifiers(doi=DOI))
    finally:
        await provider.close()
    assert hit is not None
    assert hit.is_open_access is True
    assert hit.full_text_routes[0].license == "cc-by"
    assert provider.capabilities.search is False


async def test_semantic_scholar_sends_the_key_in_a_header_only():
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.headers))
        return httpx.Response(200, json=SEMANTIC_SCHOLAR_SEARCH)

    provider = SemanticScholarProvider(
        settings=literature_settings(semantic_scholar_api_key="secret-key-value"),
        transport=httpx.MockTransport(handler),
    )
    try:
        hits = await provider.search(_query(), limit=3)
    finally:
        await provider.close()
    assert hits and hits[0].identifiers.doi == DOI
    assert seen.get("x-api-key") == "secret-key-value"
    assert "secret-key-value" not in str(seen.get("user-agent", ""))


def test_optional_providers_are_absent_without_configuration():
    settings = literature_settings(
        literature_providers="europe_pmc,crossref",
        literature_optional_providers="unpaywall,semantic_scholar",
    )
    provider_set = build_providers(settings)
    assert provider_set.names == ["europe_pmc", "crossref"]
    skipped = {item.name: item.reason for item in provider_set.skipped}
    assert "ENZYME_X_UNPAYWALL_EMAIL" in skipped["unpaywall"]
    assert "ENZYME_X_SEMANTIC_SCHOLAR_API_KEY" in skipped["semantic_scholar"]


def test_optional_providers_appear_when_configured():
    settings = literature_settings(
        literature_providers="crossref",
        literature_optional_providers="unpaywall",
        unpaywall_email="oa@example.org",
    )
    provider_set = build_providers(settings)
    assert provider_set.names == ["crossref", "unpaywall"]
    statuses = {item.name: item for item in provider_set.statuses()}
    assert statuses["unpaywall"].kind == "optional"


def test_unknown_provider_is_reported_not_silently_ignored():
    provider_set = build_providers(literature_settings(literature_providers="crossref,scopus"))
    assert provider_set.names == ["crossref"]
    assert provider_set.skipped[0].reason == "unknown provider"
