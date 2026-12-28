"""OpenAlex adapter: works, authors, institutions and citation relationships.

OpenAlex is the precedence source for citation counts and for the citation graph
(``referenced_works`` and ``cites:`` filters). It is not an authoritative source
for DOI metadata, so its bibliographic fields lose to Crossref during merging.

OpenAlex asks for a ``mailto`` so it can route "polite pool" traffic; it is only
sent when the operator configured a contact address.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from enzyme_x.literature.providers.base import (
    LiteratureProvider,
    ProviderCapabilities,
    strip_markup,
    year_from_date_parts,
)
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import (
    FullTextRoute,
    ProviderHit,
    WorkDates,
    WorkIdentifiers,
    WorkState,
)

OPENALEX_BASE_URL = "https://api.openalex.org"

_SELECT = (
    "id,doi,title,display_name,publication_year,publication_date,type,"
    "authorships,primary_location,best_oa_location,locations,open_access,"
    "cited_by_count,referenced_works,referenced_works_count,abstract_inverted_index,"
    "is_retracted,updated_date,ids"
)


class OpenAlexProvider(LiteratureProvider):
    """Official OpenAlex API (``/works``)."""

    name = "openalex"
    base_url = OPENALEX_BASE_URL
    capabilities = ProviderCapabilities(
        search=True,
        lookup=True,
        references=True,
        citations=True,
        full_text=False,
        versions=False,
        requires_contact_email=True,
        notes=[
            "citation graph via referenced_works and cites: filters",
            "abstracts are reconstructed from the inverted index",
        ],
    )

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        params = query.to_openalex_params()
        params["per-page"] = max(1, min(limit, 100))
        params["select"] = _SELECT
        contact = getattr(self.settings, "literature_contact_email", None)
        if contact:
            params["mailto"] = contact
        payload = await self.client.get_json("/works", params=params)
        items = (payload or {}).get("results") or []
        return [hit for item in items if isinstance(item, dict) and (hit := self._hit(item))]

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        if identifiers.openalex_id:
            path = f"/works/{quote(str(identifiers.openalex_id).rsplit('/', 1)[-1], safe='')}"
        elif identifiers.doi:
            path = f"/works/{quote('https://doi.org/' + str(identifiers.doi), safe='')}"
        elif identifiers.pmid:
            path = f"/works/pmid:{quote(str(identifiers.pmid), safe='')}"
        else:
            return None
        payload = await self.client.get_json(path, params={"select": _SELECT})
        return self._hit(payload) if isinstance(payload, dict) else None

    async def references(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        identifiers = work.identifiers if isinstance(work, ProviderHit) else work
        hit = await self.get(identifiers)
        if hit is None:
            return []
        raw = hit.raw_payload or {}
        out: list[WorkIdentifiers] = []
        for item in raw.get("referenced_works") or []:
            openalex_id = str(item).rsplit("/", 1)[-1]
            out.append(WorkIdentifiers(openalex_id=openalex_id))
        return out

    async def citations(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        identifiers = work.identifiers if isinstance(work, ProviderHit) else work
        openalex_id = identifiers.openalex_id
        if not openalex_id:
            hit = await self.get(identifiers)
            openalex_id = hit.identifiers.openalex_id if hit else None
        if not openalex_id:
            return []
        short = str(openalex_id).rsplit("/", 1)[-1]
        payload = await self.client.get_json(
            "/works", params={"filter": f"cites:{short}", "per-page": 50, "select": _SELECT}
        )
        out: list[WorkIdentifiers] = []
        for item in (payload or {}).get("results") or []:
            if isinstance(item, dict):
                out.append(
                    WorkIdentifiers(
                        doi=item.get("doi"),
                        openalex_id=str(item.get("id") or "").rsplit("/", 1)[-1] or None,
                    )
                )
        return out

    # -- parsing -------------------------------------------------------------
    def _hit(self, item: dict[str, Any]) -> ProviderHit | None:
        ids = item.get("ids") or {}
        openalex_url = str(item.get("id") or "")
        short_id = openalex_url.rsplit("/", 1)[-1] if openalex_url else None
        authors = []
        for authorship in item.get("authorships") or []:
            if isinstance(authorship, dict):
                name = (authorship.get("author") or {}).get("display_name")
                if name:
                    authors.append(str(name))
        primary = item.get("primary_location") or {}
        source = (primary or {}).get("source") or {}
        journal = source.get("display_name")
        oa = item.get("open_access") or {}
        best = item.get("best_oa_location") or {}
        routes: list[FullTextRoute] = []
        for key in ("pdf_url", "landing_page_url"):
            url = best.get(key) if isinstance(best, dict) else None
            if url:
                routes.append(
                    FullTextRoute(
                        kind="pdf" if key == "pdf_url" else "html",
                        url=str(url),
                        provider="openalex",
                        is_open_access=bool(oa.get("is_oa")),
                        license=(best or {}).get("license"),
                        reuse_allowed=bool(oa.get("is_oa")),
                        note="OpenAlex best open-access location",
                    )
                )
        states: list[WorkState] = []
        if item.get("is_retracted"):
            states.append(WorkState.RETRACTION)
        work_type = str(item.get("type") or "").lower()
        source_type = str(source.get("type") or "").lower()
        if work_type in {"preprint", "posted-content"} or source_type == "repository":
            states.append(WorkState.PREPRINT)
        elif work_type:
            states.append(WorkState.PEER_REVIEWED)
        reference_ids = [
            WorkIdentifiers(openalex_id=str(value).rsplit("/", 1)[-1])
            for value in item.get("referenced_works") or []
        ]
        return self.hit(
            provider_id=short_id or str(item.get("doi") or "unknown"),
            raw=item,
            identifiers=WorkIdentifiers(
                doi=item.get("doi"),
                pmid=str(ids["pmid"]).rsplit("/", 1)[-1] if ids.get("pmid") else None,
                pmcid=(str(ids["pmcid"]).rsplit("/", 1)[-1] if ids.get("pmcid") else None),
                openalex_id=short_id,
            ),
            title=item.get("title") or item.get("display_name"),
            abstract=_abstract(item.get("abstract_inverted_index")),
            authors=authors,
            journal=str(journal) if journal else None,
            year=year_from_date_parts({"date-parts": [[item.get("publication_year")]]})
            or _int(item.get("publication_year")),
            dates=_dates(item.get("publication_date")),
            states=_unique(states),
            publication_type=work_type or None,
            is_open_access=bool(oa.get("is_oa")) if oa else None,
            license=(best or {}).get("license") or primary.get("license"),
            full_text_routes=routes,
            citation_count=_int(item.get("cited_by_count")),
            reference_count=_int(item.get("referenced_works_count")),
            references=reference_ids,
            url=openalex_url or None,
        )


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _unique(states: list[WorkState]) -> list[WorkState]:
    out: list[WorkState] = []
    for state in states:
        if state not in out:
            out.append(state)
    return out


def _abstract(inverted: Any) -> str | None:
    """Reconstruct an abstract from OpenAlex's inverted index."""
    if not isinstance(inverted, dict) or not inverted:
        return None
    positions: list[tuple[int, str]] = []
    for word, indexes in inverted.items():
        for index in indexes or []:
            try:
                positions.append((int(index), str(word)))
            except (TypeError, ValueError):
                continue
    if not positions:
        return None
    positions.sort()
    return strip_markup(" ".join(word for _, word in positions))


def _dates(value: Any) -> WorkDates:
    from datetime import date

    if not value:
        return WorkDates()
    try:
        parsed = date.fromisoformat(str(value)[:10])
    except ValueError:
        return WorkDates(reported=str(value))
    return WorkDates(published=parsed, reported=str(value))


__all__ = ["OPENALEX_BASE_URL", "OpenAlexProvider"]
