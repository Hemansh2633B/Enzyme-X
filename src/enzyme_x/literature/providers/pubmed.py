"""NCBI PubMed / PMC adapter (E-utilities).

Two E-utilities calls cover metadata: ``esearch`` for ids and ``esummary`` for
records. Single-record lookups use ``efetch`` (XML) because it carries the
abstract, publication types, the comments/corrections list (retractions) and, for
PMC-deposited articles, the reference list.

NCBI asks heavy users to send an API key and a tool/email identifier; both are
optional and only sent when configured. The PMC route is advertised but not
claimed to be open access: the open-access check happens in the full-text
resolver, which is the component allowed to make that decision.
"""

from __future__ import annotations

from typing import Any

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.literature.providers.base import (
    LiteratureProvider,
    ProviderCapabilities,
    state_from_labels,
)
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import (
    FullTextRoute,
    ProviderHit,
    WorkDates,
    WorkIdentifiers,
    WorkState,
)

PUBMED_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class PubMedProvider(LiteratureProvider):
    """Official NCBI E-utilities (``esearch``/``esummary``/``efetch``)."""

    name = "pubmed"
    base_url = PUBMED_BASE_URL
    capabilities = ProviderCapabilities(
        search=True,
        lookup=True,
        references=True,
        citations=False,
        full_text=False,
        versions=False,
        notes=[
            "metadata only; full text is not served by PubMed",
            "PMC article routes must be confirmed by the open-access resolver",
            "no cited-by endpoint in E-utilities, so citations are not declared",
        ],
    )

    # -- request helpers -----------------------------------------------------
    def _common_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"db": "pubmed", "tool": "enzyme-x"}
        api_key = getattr(self.settings, "ncbi_api_key", None)
        if api_key:
            params["api_key"] = api_key
        email = getattr(self.settings, "literature_contact_email", None)
        if email:
            params["email"] = email
        return params

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        term = query.to_pubmed()
        if not term:
            return []
        params = {
            **self._common_params(),
            "term": term,
            "retmode": "json",
            "retmax": max(1, min(limit, 100)),
            "sort": "relevance",
        }
        payload = await self.client.get_json("/esearch.fcgi", params=params)
        result = (payload or {}).get("esearchresult") or {}
        id_list = [str(item) for item in result.get("idlist") or []]
        if not id_list:
            return []
        return await self._summaries(id_list)

    async def _summaries(self, ids: list[str]) -> list[ProviderHit]:
        params = {**self._common_params(), "id": ",".join(ids), "retmode": "json"}
        payload = await self.client.get_json("/esummary.fcgi", params=params)
        result = (payload or {}).get("result") or {}
        hits: list[ProviderHit] = []
        for pmid in ids:
            record = result.get(pmid)
            if isinstance(record, dict):
                hits.append(self._hit_from_summary(record, pmid, raw=record))
        return hits

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        pmid = identifiers.pmid
        if not pmid:
            return None
        params = {**self._common_params(), "id": str(pmid), "retmode": "xml"}
        text = await self.client.get_text("/efetch.fcgi", params=params)
        if not text or "<PubmedArticle" not in text:
            return None
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise SourceResponseError(f"PubMed returned malformed XML: {exc}") from exc
        except DefusedXmlException as exc:
            raise SourceResponseError(
                f"PubMed returned XML with a DTD or entities ({type(exc).__name__}); refused"
            ) from exc
        article = root.find(".//PubmedArticle")
        if article is None:
            return None
        return self._hit_from_xml(article, pmid)

    async def references(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        identifiers = work.identifiers if isinstance(work, ProviderHit) else work
        if not identifiers.pmid:
            return []
        params = {**self._common_params(), "id": str(identifiers.pmid), "retmode": "xml"}
        text = await self.client.get_text("/efetch.fcgi", params=params)
        try:
            root = ET.fromstring(text)
        except (ET.ParseError, DefusedXmlException):
            # A reference list is optional data: a malformed or unsafe payload is
            # reported as "no references", never as a partial parse.
            return []
        out: list[WorkIdentifiers] = []
        for citation in root.findall(".//ReferenceList/Reference"):
            doi = None
            pmid_value = None
            for identifier in citation.findall("ArticleIdList/ArticleId"):
                id_type = (identifier.get("IdType") or "").lower()
                if id_type == "doi":
                    doi = identifier.text
                elif id_type == "pubmed":
                    pmid_value = identifier.text
            if doi or pmid_value:
                out.append(WorkIdentifiers(doi=doi, pmid=pmid_value))
        return out

    # -- parsing -------------------------------------------------------------
    def _hit_from_summary(
        self, record: dict[str, Any], pmid: str, *, raw: dict[str, Any] | None
    ) -> ProviderHit:
        doi = None
        pmcid = None
        for identifier in record.get("articleids") or []:
            if not isinstance(identifier, dict):
                continue
            id_type = str(identifier.get("idtype") or "").lower()
            value = identifier.get("value")
            if id_type == "doi" and value:
                doi = str(value)
            elif id_type == "pmc" and value:
                pmcid = str(value)
        authors = [
            str(item.get("name"))
            for item in record.get("authors") or []
            if isinstance(item, dict) and item.get("name")
        ]
        labels = [str(item) for item in record.get("pubtype") or []]
        states = state_from_labels(labels)
        if not states:
            states = [WorkState.PEER_REVIEWED]
        year = _year(record.get("pubdate"))
        return self.hit(
            provider_id=pmid,
            raw=raw,
            identifiers=WorkIdentifiers(doi=doi, pmid=pmid, pmcid=pmcid),
            title=str(record.get("title") or "") or None,
            authors=authors,
            journal=str(record.get("fulljournalname") or record.get("source") or "") or None,
            year=year,
            dates=WorkDates(published=_date(year), reported=str(record.get("pubdate") or "")),
            states=_unique(states),
            publication_type=", ".join(labels) or None,
            full_text_routes=_pmc_routes(pmcid),
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            reference_count=None,
        )

    def _hit_from_xml(self, article: ET.Element, pmid: str) -> ProviderHit:
        doi = None
        pmcid = None
        for identifier in article.findall(".//ArticleIdList/ArticleId"):
            id_type = (identifier.get("IdType") or "").lower()
            if id_type == "doi":
                doi = identifier.text
            elif id_type == "pmc":
                pmcid = identifier.text
        authors: list[str] = []
        for author in article.findall(".//AuthorList/Author"):
            collective = author.findtext("CollectiveName")
            if collective:
                authors.append(collective.strip())
                continue
            last = author.findtext("LastName")
            fore = author.findtext("ForeName")
            if last and fore:
                authors.append(f"{fore} {last}")
            elif last:
                authors.append(last)
        abstract_parts = [
            (node.text or "").strip()
            for node in article.findall(".//Abstract/AbstractText")
            if (node.text or "").strip()
        ]
        labels = [str(node.text or "") for node in article.findall(".//PublicationType")]
        for comment in article.findall(".//CommentsCorrections"):
            ref_type = str(comment.get("RefType") or "")
            if "Retract" in ref_type:
                labels.append("Retracted Publication")
            elif "ExpressionOfConcern" in ref_type:
                labels.append("Expression of Concern")
            elif "Erratum" in ref_type:
                labels.append("Published Erratum")
        states = state_from_labels(labels) or [WorkState.PEER_REVIEWED]
        year = _year(article.findtext(".//JournalIssue/PubDate/Year"))
        month = article.findtext(".//JournalIssue/PubDate/Month")
        references: list[WorkIdentifiers] = []
        for citation in article.findall(".//ReferenceList/Reference"):
            ref_doi = None
            ref_pmid = None
            for identifier in citation.findall("ArticleIdList/ArticleId"):
                id_type = (identifier.get("IdType") or "").lower()
                if id_type == "doi":
                    ref_doi = identifier.text
                elif id_type == "pubmed":
                    ref_pmid = identifier.text
            if ref_doi or ref_pmid:
                references.append(WorkIdentifiers(doi=ref_doi, pmid=ref_pmid))
        return self.hit(
            provider_id=pmid,
            raw={"pmid": pmid, "title": article.findtext(".//ArticleTitle")},
            identifiers=WorkIdentifiers(doi=doi, pmid=pmid, pmcid=pmcid),
            title=(article.findtext(".//ArticleTitle") or "").strip() or None,
            abstract=" ".join(abstract_parts) or None,
            authors=authors,
            journal=(article.findtext(".//Journal/Title") or "").strip() or None,
            year=year,
            dates=WorkDates(published=_date(year), reported=f"{year or ''} {month or ''}".strip()),
            states=_unique(states),
            publication_type=", ".join(labels) or None,
            full_text_routes=_pmc_routes(pmcid),
            references=references,
            reference_count=len(references) or None,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        )


def _pmc_routes(pmcid: str | None) -> list[FullTextRoute]:
    if not pmcid:
        return []
    return [
        FullTextRoute(
            kind="pmc_article",
            url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
            provider="pubmed",
            is_open_access=None,
            reuse_allowed=False,
            note="PMC route; open-access status is confirmed by the full-text resolver",
        )
    ]


def _unique(states: list[WorkState]) -> list[WorkState]:
    out: list[WorkState] = []
    for state in states:
        if state not in out:
            out.append(state)
    return out


def _year(value: Any) -> int | None:
    if not value:
        return None
    text = str(value)
    for index in range(len(text) - 3):
        chunk = text[index : index + 4]
        if chunk.isdigit() and 1500 <= int(chunk) <= 2100:
            return int(chunk)
    return None


def _date(year: int | None) -> Any:
    from datetime import date

    return date(year, 1, 1) if year else None


__all__ = ["PUBMED_BASE_URL", "PubMedProvider"]
