"""Open-access full-text parsing and evidence-span verification."""

from __future__ import annotations

import pytest
from literature_support import (
    DOI,
    JATS_XML,
    PMCID,
    FakeProvider,
    StubResolver,
    make_hit,
    provider_set,
    service_with,
)

from enzyme_x.literature.errors import FullTextUnavailable, LiteratureError
from enzyme_x.literature.fulltext import (
    FullTextResolver,
    document_checksum,
    parse_jats,
)
from enzyme_x.literature.spans import MISMATCH, VERIFIED, locate_span, offsets_slice, verify_span


@pytest.fixture()
def document():
    return parse_jats(
        JATS_XML,
        pmcid=PMCID,
        doi=DOI,
        work_id="work:doi:10.1038_x",
        url="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7116548/fullTextXML",
    )


def test_jats_parsing_keeps_sections_paragraphs_and_locators(document):
    titles = [section.title for section in document.sections]
    assert titles == ["Abstract", "Results", "Methods"]

    paragraphs = document.paragraphs()
    assert all(paragraph.xpath.startswith("/article/") for paragraph in paragraphs)
    assert all(paragraph.section for paragraph in paragraphs)
    assert document.title.startswith("An engineered PET depolymerase")
    assert document.license and "creativecommons" in document.license
    assert document.is_open_access is True
    assert len(document.source_checksum) == 64
    assert document_checksum(document)

    summary = document.summary()
    assert summary["section_count"] == 3
    assert summary["paragraph_count"] == len(paragraphs)


def test_abstract_paragraph_is_located_under_front():
    document = parse_jats(JATS_XML, pmcid=PMCID, work_id="work:x")
    abstract = [item for item in document.paragraphs() if item.kind == "abstract"]
    assert abstract and abstract[0].xpath.startswith("/article/front/abstract")


def test_malformed_or_empty_documents_are_refused():
    with pytest.raises(FullTextUnavailable) as empty:
        parse_jats("   ", pmcid=PMCID, work_id="work:x")
    assert empty.value.code == "empty_document"

    with pytest.raises(FullTextUnavailable) as broken:
        parse_jats("<article><body>", pmcid=PMCID, work_id="work:x")
    assert broken.value.code == "parse_failed"

    with pytest.raises(FullTextUnavailable) as not_jats:
        parse_jats("<html><body><p>x</p></body></html>", pmcid=PMCID, work_id="work:x")
    assert not_jats.value.code in {"not_jats", "no_sections"}


def test_resolver_refuses_works_without_a_pmcid():
    resolver = FullTextResolver()
    with pytest.raises(FullTextUnavailable) as excinfo:
        import asyncio

        asyncio.run(resolver.fetch(pmcid=None, doi=DOI, work_id="work:x"))
    assert excinfo.value.code == "no_open_access_route"


def test_service_full_text_refuses_a_work_without_open_access(document):
    closed = make_hit(provider="crossref", doi=DOI, is_open_access=False)
    service = service_with(FakeProvider("crossref", [closed]))

    with pytest.raises(LiteratureError) as excinfo:
        service.full_text(DOI)
    assert excinfo.value.code == "not_open_access"
    assert "no PMCID" in str(excinfo.value)


def test_service_full_text_uses_the_injected_resolver_and_budgets_characters(document):
    hit = make_hit(provider="europe_pmc", doi=DOI, pmcid=PMCID, is_open_access=True)
    resolver = StubResolver(document)
    from enzyme_x.literature.service import LiteratureService

    service = LiteratureService(
        providers=provider_set(FakeProvider("europe_pmc", [hit])),
        resolver=resolver,
    )
    payload = service.full_text(DOI, max_chars=120)
    assert resolver.calls and resolver.calls[0]["pmcid"] == PMCID
    assert payload["document"]["pmcid"] == PMCID
    assert payload["paragraphs"]
    assert payload["truncated"] is True  # the budget is smaller than the article


def test_exact_span_location_records_offsets(document):
    quote = "The engineered PETase produced 1.2 mM TPA release from PET film at 72 °C"
    span = locate_span(document, quote)

    assert span.status == VERIFIED
    assert span.match == "exact"
    assert span.section == "Results"
    assert span.xpath == "/article/body/sec[1]/p[1]"
    assert span.char_start is not None and span.char_end is not None
    assert offsets_slice(document, span) == quote
    assert span.quote_checksum and span.source_checksum == document.source_checksum


def test_whitespace_and_case_differences_still_locate(document):
    span = locate_span(document, "the   ENGINEERED petase PRODUCED 1.2 mM TPA")
    assert span.status == VERIFIED
    assert span.match == "normalised"
    assert offsets_slice(document, span)


def test_fabricated_quote_is_a_mismatch(document):
    span = locate_span(document, "The enzyme achieved 99% depolymerisation in one hour")
    assert span.status == MISMATCH
    assert span.match == MISMATCH
    assert span.document_checksum is not None


def test_span_verified_against_other_text_is_rejected(document):
    span = locate_span(document, "The engineered PETase produced 1.2 mM TPA release")
    assert span.status == VERIFIED
    other = parse_jats(
        "<article><body><sec><title>Results</title>"
        "<p>Something else entirely.</p></sec></body></article>",
        pmcid=PMCID,
        work_id="work:other",
    )
    revalidated = verify_span(other, span)
    assert revalidated.status == MISMATCH


def test_section_scoping_prefers_the_requested_section(document):
    span = locate_span(document, "mass loss was measured after 48 h", section="Methods")
    assert span.status == VERIFIED
    assert span.section == "Methods"


def test_entity_expansion_and_external_dtds_are_refused():
    bombs = [
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
        '<!ENTITY lol2 "&lol;&lol;&lol;&lol;">]><article><body><p>&lol2;</p></body></article>',
        '<?xml version="1.0"?><!DOCTYPE article ['
        '<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<article><body><p>&xxe;</p></body></article>",
    ]
    for payload in bombs:
        with pytest.raises(FullTextUnavailable) as excinfo:
            parse_jats(payload, pmcid=PMCID, work_id="work:x")
        assert excinfo.value.code == "unsafe_xml"
        assert "never expanded" in str(excinfo.value)
