"""Semantic Scholar adapter (optional source, opt-in only).

Semantic Scholar's API terms include rate limits and an API key for sustained
use, so this provider is disabled unless the operator sets
``ENZYME_X_SEMANTIC_SCHOLAR_API_KEY`` **and** lists it in
``ENZYME_X_LITERATURE_OPTIONAL_PROVIDERS``. Without a key the unauthenticated
endpoint is heavily throttled and would make the whole search unreliable, so the
layer refuses to pretend otherwise: no key, no provider.

The API key is sent only in the ``x-api-key`` header and never appears in logs,
tool output or the audit trail.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from enzyme_x.literature.providers.base import (
    LiteratureProvider,
    ProviderCapabilities,
    strip_markup,
)
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import (
    FullTextRoute,
    ProviderHit,
    WorkDates,
    WorkIdentifiers,
    WorkState,
)

SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"

_FIELDS = (
    "title,abstract,year,publicationDate,venue,authors,externalIds,citationCount,"
    "referenceCount,publicationTypes,isOpenAccess,openAccessPdf,references.title,"
    "references.externalIds,citations.title,citations.externalIds"
)


class SemanticScholarProvider(LiteratureProvider):
    """Official Semantic Scholar Graph API."""

    name = "semantic_scholar"
    base_url = SEMANTIC_SCHOLAR_BASE_URL
    capabilities = ProviderCapabilities(
        search=True,
        lookup=True,
        references=True,
        citations=True,
        full_text=False,
        versions=False,
        requires_credentials=True,
        notes=[
            "opt-in only: requires an API key and explicit configuration",
            "API terms apply; the key is sent as x-api-key and never logged",
        ],
    )
    requires = ("semantic_scholar_api_key",)

    def _headers(self) -> dict[str, str]:
        key = getattr(self.settings, "semantic_scholar_api_key", None)
        return {"x-api-key": str(key)} if key else {}

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        text = " ".join(
            [
                *(query.values("title") or []),
                *(query.domain_terms() or []),
                query.free_text.strip(),
            ]
        ).strip()
        if not text:
            return []
        payload = await self.client.request(
            "/paper/search",
            params={"query": text, "limit": max(1, min(limit, 100)), "fields": _FIELDS},
            headers=self._headers(),
        )
        body = payload.json()
        items = (body or {}).get("data") or []
        return [hit for item in items if isinstance(item, dict) and (hit := self._hit(item))]

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        if identifiers.semantic_scholar_id:
            path = f"/paper/{quote(str(identifiers.semantic_scholar_id), safe='')}"
        elif identifiers.doi:
            path = f"/paper/DOI:{quote(str(identifiers.doi), safe='')}"
        elif identifiers.pmid:
            path = f"/paper/PMID:{quote(str(identifiers.pmid), safe='')}"
        else:
            return None
        response = await self.client.request(
            path, params={"fields": _FIELDS}, headers=self._headers()
        )
        payload = response.json()
        return self._hit(payload) if isinstance(payload, dict) else None

    def _hit(self, item: dict[str, Any]) -> ProviderHit | None:
        paper_id = item.get("paperId")
        if not paper_id:
            return None
        external = item.get("externalIds") or {}
        authors = [
            str(author.get("name"))
            for author in item.get("authors") or []
            if isinstance(author, dict) and author.get("name")
        ]
        routes: list[FullTextRoute] = []
        oa_pdf = item.get("openAccessPdf") or {}
        if isinstance(oa_pdf, dict) and oa_pdf.get("url"):
            routes.append(
                FullTextRoute(
                    kind="pdf",
                    url=str(oa_pdf["url"]),
                    provider=self.name,
                    is_open_access=bool(item.get("isOpenAccess")),
                    reuse_allowed=False,
                    note="open-access PDF per Semantic Scholar; licence unknown",
                )
            )
        labels = [str(label) for label in item.get("publicationTypes") or []]
        states = [WorkState.PEER_REVIEWED] if labels else []
        if item.get("venue") in {None, ""} and not labels:
            states = [WorkState.PREPRINT]
        year = item.get("year")
        return self.hit(
            provider_id=str(paper_id),
            raw=item,
            identifiers=WorkIdentifiers(
                doi=external.get("DOI"),
                pmid=str(external["PubMed"]) if external.get("PubMed") else None,
                pmcid=str(external["PubMedCentral"]) if external.get("PubMedCentral") else None,
                semantic_scholar_id=str(paper_id),
            ),
            title=item.get("title"),
            abstract=strip_markup(item.get("abstract")),
            authors=authors,
            journal=item.get("venue") or None,
            year=int(year) if year else None,
            dates=_dates(item.get("publicationDate")),
            states=states,
            publication_type=", ".join(labels) or None,
            is_open_access=item.get("isOpenAccess"),
            full_text_routes=routes,
            citation_count=item.get("citationCount"),
            reference_count=item.get("referenceCount"),
            references=_relations(item.get("references")),
            citations=_relations(item.get("citations")),
            url=f"https://www.semanticscholar.org/paper/{paper_id}",
        )


def _relations(items: Any) -> list[WorkIdentifiers]:
    out: list[WorkIdentifiers] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        external = item.get("externalIds") or {}
        out.append(
            WorkIdentifiers(
                doi=external.get("DOI"),
                pmid=str(external["PubMed"]) if external.get("PubMed") else None,
                semantic_scholar_id=str(item.get("paperId")) if item.get("paperId") else None,
            )
        )
    return out


def _dates(value: Any) -> WorkDates:
    from datetime import date

    if not value:
        return WorkDates()
    try:
        return WorkDates(published=date.fromisoformat(str(value)[:10]), reported=str(value))
    except ValueError:
        return WorkDates(reported=str(value))


__all__ = ["SEMANTIC_SCHOLAR_BASE_URL", "SemanticScholarProvider"]
