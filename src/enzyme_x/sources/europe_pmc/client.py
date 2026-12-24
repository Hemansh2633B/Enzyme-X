"""Europe PMC adapter.

Europe PMC (https://www.ebi.ac.uk/europepmc/webservices/rest/) provides
open literature metadata and open-access full texts. Only legally accessible
full text is retrieved; paywalled content is never bypassed. Abstracts are
treated as literature assertions, not proof of a measured property.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from enzyme_x.core.enums import PublicationType, TransformationVersion
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.identifiers import normalize_doi, normalize_pmcid, normalize_pmid
from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.logging import get_logger
from enzyme_x.sources.base import BaseSourceAdapter, HttpSourceClient

logger = get_logger(__name__)

EUROPEPMC_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/"

# Curated PET-focused search vocabulary (research-topic expansion lives in
# enzyme_x.research.query; these are the Europe PMC terms themselves).
PET_SEARCH_TERMS = [
    "PETase",
    "PET hydrolase",
    "polyethylene terephthalate hydrolase",
    "cutinase PET degradation",
    "enzymatic PET depolymerization",
    "MHETase",
]


class EuropePMCSearchPage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    hit_count: int | None = None
    next_cursor_mark: str | None = None
    results: list[PublicationRecord] = Field(default_factory=list)
    raw: dict[str, Any] | None = None


def _parse_year(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value)[:4])
    except (TypeError, ValueError):
        return None


def _parse_date(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value)
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d"):
        try:
            from datetime import datetime as _dt

            parsed = _dt.strptime(text[:19], fmt)
            return parsed.replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"y", "yes", "true", "1"}:
        return True
    if text in {"n", "no", "false", "0"}:
        return False
    return None


def parse_europepmc_result(payload: dict[str, Any]) -> PublicationRecord:
    """Normalize one Europe PMC search result object."""
    if not isinstance(payload, dict):
        raise SourceResponseError("Europe PMC result is not an object")

    authors: list[str] = []
    author_list = payload.get("authorList") or {}
    if isinstance(author_list, dict):
        for author in author_list.get("author") or []:
            if isinstance(author, dict):
                full = author.get("fullName")
                if full:
                    authors.append(str(full))
    if not authors and payload.get("authorString"):
        authors = [a.strip() for a in str(payload["authorString"]).split(",") if a.strip()]

    journal = payload.get("journalTitle")
    journal_info = payload.get("journalInfo") or {}
    if isinstance(journal_info, dict):
        journal_obj = journal_info.get("journal") or {}
        if isinstance(journal_obj, dict) and journal_obj.get("title"):
            journal = journal_obj.get("title")

    pub_types = payload.get("pubTypeList") or {}
    pub_type_values = pub_types.get("pubType") if isinstance(pub_types, dict) else None
    publication_type = PublicationType.OTHER
    if pub_type_values:
        label = " ".join(str(p) for p in pub_type_values)
        publication_type = PublicationType.from_pub_type(label)

    pmcid = normalize_pmcid(payload.get("pmcid"))
    source = str(payload.get("source") or "europepmc").lower()
    source_id = str(payload.get("id")) if payload.get("id") is not None else None

    doi = normalize_doi(payload.get("doi"))
    pmid = normalize_pmid(payload.get("pmid"))
    if not pmid and source == "med" and source_id:
        pmid = normalize_pmid(source_id)
    if not pmcid and source == "pmc" and source_id:
        pmcid = normalize_pmcid(source_id)

    citation_metadata: dict[str, Any] = {
        key: payload[key]
        for key in (
            "volume",
            "issue",
            "pageInfo",
            "isOpenAccess",
            "inEPMC",
            "inPMC",
            "hasPDF",
            "hasBook",
            "citedByCount",
            "firstIndexDate",
            "firstPublicationDate",
        )
        if payload.get(key) is not None
    }

    return PublicationRecord(
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        title=payload.get("title"),
        authors=authors,
        journal=journal,
        publication_year=_parse_year(payload.get("pubYear")),
        publication_date=_parse_date(payload.get("firstPublicationDate")),
        abstract=payload.get("abstractText"),
        publication_type=publication_type,
        is_open_access=_bool(payload.get("isOpenAccess")),
        full_text_available=_bool(payload.get("inEPMC"))
        if payload.get("inEPMC") is not None
        else _bool(payload.get("hasPDF")),
        full_text_url=(f"https://europepmc.org/articles/{pmcid}" if pmcid else None),
        source_url=(
            f"https://europepmc.org/article/{source}/{source_id}"
            if source_id
            else "https://europepmc.org/"
        ),
        citation_metadata=citation_metadata,
        source="europepmc",
        source_id=source_id,
        raw_payload=payload,
        retrieved_at=datetime.now(UTC),
    )


class EuropePMCAdapter(BaseSourceAdapter):
    """Adapter for the Europe PMC REST service."""

    name = "europepmc"
    base_url = EUROPEPMC_BASE_URL
    transformation_version = TransformationVersion.EUROPEPMC_PUBLICATION.value

    def __init__(self, client: HttpSourceClient | None = None, **kwargs: Any) -> None:
        super().__init__(client or HttpSourceClient(EUROPEPMC_BASE_URL, **kwargs))

    async def health_check(self) -> bool:
        try:
            await self.search("PETase", page_size=1)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Europe PMC health check failed: %s", exc)
            return False

    async def search_page(
        self,
        query: str,
        *,
        page_size: int = 25,
        cursor_mark: str = "*",
        result_type: str = "core",
        format: str = "json",
    ) -> EuropePMCSearchPage:
        params: dict[str, Any] = {
            "query": query,
            "format": format,
            "pageSize": max(1, min(page_size, 1000)),
            "cursorMark": cursor_mark,
            "resultType": result_type,
        }
        payload = await self.client.get_json("/search", params=params)
        if not isinstance(payload, dict):
            raise SourceResponseError("Europe PMC search returned an unexpected payload")
        result_list = payload.get("resultList") or {}
        items = result_list.get("result") or [] if isinstance(result_list, dict) else []
        results = [parse_europepmc_result(item) for item in items if isinstance(item, dict)]
        next_cursor = payload.get("nextCursorMark")
        return EuropePMCSearchPage(
            hit_count=payload.get("hitCount"),
            next_cursor_mark=str(next_cursor) if next_cursor else None,
            results=results,
            raw=payload,
        )

    async def iter_search(
        self,
        query: str,
        *,
        page_size: int = 25,
        max_records: int = 0,
        result_type: str = "core",
    ) -> AsyncIterator[PublicationRecord]:
        cursor = "*"
        fetched = 0
        while True:
            page = await self.search_page(
                query, page_size=page_size, cursor_mark=cursor, result_type=result_type
            )
            if not page.results:
                break
            for record in page.results:
                yield record
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            if not page.next_cursor_mark or page.next_cursor_mark == cursor:
                break
            cursor = page.next_cursor_mark

    async def search(
        self, query: str, *, page_size: int = 25, max_records: int = 0
    ) -> list[PublicationRecord]:
        out: list[PublicationRecord] = []
        async for record in self.iter_search(query, page_size=page_size, max_records=max_records):
            out.append(record)
        return out

    async def get_by_doi(self, doi: str) -> PublicationRecord | None:
        normalized = normalize_doi(doi)
        if not normalized:
            return None
        records = await self.search(f'DOI:"{normalized}"', page_size=5)
        for record in records:
            if record.doi == normalized:
                return record
        return records[0] if records else None

    async def get_by_pmid(self, pmid: str) -> PublicationRecord | None:
        normalized = normalize_pmid(pmid)
        if not normalized:
            return None
        records = await self.search(f"EXT_ID:{normalized}", page_size=5)
        for record in records:
            if record.pmid == normalized:
                return record
        return records[0] if records else None

    async def get_full_text_xml(self, pmcid: str) -> str:
        """Retrieve open-access full text XML for a PMCID.

        Raises :class:`SourceResponseError` if Europe PMC has no full text
        for the article — callers must degrade gracefully.
        """
        normalized = normalize_pmcid(pmcid)
        if not normalized:
            raise SourceResponseError("empty PMCID")
        return await self.client.get_text(f"/{quote(normalized, safe='')}/fullTextXML")

    async def annotate(self, pmcid: str) -> Any:
        """Fetch Europe PMC text annotations (best effort, optional)."""
        normalized = normalize_pmcid(pmcid) or ""
        return await self.client.get_json(
            f"/{quote(normalized, safe='')}/annotations", use_cache=False
        )
