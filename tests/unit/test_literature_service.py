"""The literature service facade: federated search, relations, graph and dossier."""

from __future__ import annotations

import pytest
from literature_support import (
    DOI,
    PMCID,
    PMID,
    FakeProvider,
    literature_settings,
    make_hit,
    provider_set,
    service_with,
)

from enzyme_x.literature.errors import LiteratureError, NoProviderError
from enzyme_x.literature.providers.base import ProviderCapabilities
from enzyme_x.literature.providers.registry import ProviderSet, ProviderStatus
from enzyme_x.literature.records import WorkIdentifiers
from enzyme_x.literature.service import LiteratureService, identifiers_from


def _crossref():
    return FakeProvider(
        "crossref",
        [make_hit(provider="crossref", doi=DOI, citation_count=1500, is_open_access=True)],
        references=[WorkIdentifiers(doi="10.1000/ref-one")],
        citations=[],
    )


def _openalex():
    return FakeProvider(
        "openalex",
        [
            make_hit(
                provider="openalex",
                provider_id="W3012345678",
                doi=DOI,
                openalex_id="W3012345678",
                citation_count=1600,
            )
        ],
        references=[WorkIdentifiers(openalex_id="W2023456789")],
        citations=[WorkIdentifiers(doi="10.1000/cite-one")],
    )


def test_federated_search_deduplicates_across_providers():
    service = service_with(_crossref(), _openalex())
    result = service.search("PET hydrolase", limit=5)

    assert result.counts["hits"] == 2
    assert result.counts["works"] == 1
    assert len(result.works) == 1
    work = result.works[0].work
    assert work.providers == ["crossref", "openalex"]
    assert work.identifiers.doi == DOI
    assert {status["name"] for status in result.provider_status} == {"crossref", "openalex"}
    payload = result.to_dict()
    assert payload["works"][0]["score"] > 0
    assert payload["works"][0]["components"]
    assert payload["ranking"]["title_match"]


def test_search_reports_a_failing_provider_without_failing_the_call():
    broken = FakeProvider("openalex", search_error=RuntimeError("gateway timeout"))
    service = service_with(_crossref(), broken)
    result = service.search("PET hydrolase", limit=5)
    assert result.works
    assert result.provider_errors and result.provider_errors[0]["provider"] == "openalex"
    assert "gateway timeout" in result.provider_errors[0]["error"]


def test_search_without_any_provider_is_an_explicit_error():
    service = LiteratureService(
        providers=ProviderSet(
            [], [ProviderStatus(name="crossref", enabled=False, kind="canonical", reason="missing")]
        )
    )
    with pytest.raises(NoProviderError):
        service.search("PET hydrolase")


def test_search_reports_skipped_providers():
    service = LiteratureService(
        providers=ProviderSet(
            [_crossref()],
            [ProviderStatus(name="unpaywall", enabled=False, kind="optional", reason="no email")],
        )
    )
    result = service.search("PET", limit=3)
    skipped = [item for item in result.provider_status if not item["enabled"]]
    assert skipped and skipped[0]["reason"] == "no email"


def test_identifier_parsing_covers_every_supported_form():
    assert identifiers_from("10.1038/abc").doi == "10.1038/abc"
    assert identifiers_from("DOI:10.1038/ABC").doi == "10.1038/abc"
    assert identifiers_from(PMID).pmid == PMID
    assert identifiers_from(PMCID).pmcid == PMCID
    assert identifiers_from("W3012345678").openalex_id == "W3012345678"
    with pytest.raises(LiteratureError):
        identifiers_from("   ")


def test_get_publication_unknown_identifier_is_reported():
    service = service_with(_crossref())
    with pytest.raises(LiteratureError) as excinfo:
        service.get_publication("10.9999/does-not-exist")
    assert excinfo.value.code == "not_found"


def test_relations_name_the_provider_and_the_node():
    service = service_with(_crossref(), _openalex())
    references = service.references(DOI, limit=10)
    assert references["relation"] == "references"
    assert references["count"] >= 2
    providers = {item["provider"] for item in references["items"]}
    assert providers == {"crossref", "openalex"}
    assert all(item["node_id"].startswith(("doi:", "openalex:")) for item in references["items"])

    citations = service.citations(DOI, limit=10)
    assert "openalex" in citations["providers_used"]
    assert citations["items"][0]["provider"] == "openalex"
    assert citations["items"][0]["doi"] == "10.1000/cite-one"


def test_relation_without_a_capable_provider_warns():
    plain = FakeProvider(
        "crossref",
        [make_hit(provider="crossref")],
        capabilities=ProviderCapabilities(
            search=True, lookup=True, references=False, citations=False
        ),
    )
    service = service_with(plain)
    payload = service.citations(DOI)
    assert payload["count"] == 0
    assert payload["warnings"]


def test_citation_graph_records_provenance_on_every_edge():
    service = service_with(_crossref(), _openalex())
    graph = service.citation_graph(DOI, depth=1, max_nodes=10)
    payload = graph.to_dict()

    assert payload["edge_count"] >= 2
    assert all(edge["provider"] in {"crossref", "openalex"} for edge in payload["edges"])
    assert all(edge["retrieved_at"] for edge in payload["edges"])
    assert payload["nodes"][0]["is_seed"] is True
    assert payload["relations"]["cited_by"] >= 1


def test_citation_graph_is_bounded_and_says_so():
    service = service_with(_openalex())
    graph = service.citation_graph(DOI, depth=1, max_nodes=1)
    payload = graph.to_dict()
    assert payload["truncated"] is True
    assert any("truncated" in warning for warning in payload["warnings"])


def test_dossier_collects_works_versions_and_warnings():
    service = service_with(_crossref(), _openalex())
    payload = service.dossier("PET hydrolase", limit=3)
    assert payload["entries"]
    entry = payload["entries"][0]
    assert entry["work"]["identifiers"]["doi"] == DOI
    assert entry["versions"]["versions"]
    assert entry["score_components"]
    assert any("cite" in warning for warning in payload["warnings"])


def test_model_rerank_requires_the_operator_switch():
    calls: list[str] = []

    def reranker(query: str, works):  # noqa: ANN001 - test double
        calls.append(query)
        return {work.work_id: 1.0 for work in works}

    service = LiteratureService(
        literature_settings(literature_model_rerank=False),
        providers=provider_set(_crossref(), _openalex()),
        reranker=reranker,
    )
    result = service.search("PET hydrolase", limit=3)
    assert calls == []  # disabled by configuration
    assert all(not item.model_applied for item in result.works)

    enabled = LiteratureService(
        literature_settings(literature_model_rerank=True),
        providers=provider_set(_crossref(), _openalex()),
        reranker=reranker,
    )
    enabled.search("PET hydrolase", limit=3)
    assert calls == ["PET hydrolase"]
