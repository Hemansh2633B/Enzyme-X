"""Crossref adapter: bibliographic metadata and DOI resolution.

Crossref is the registration authority for DOIs, so it is the precedence source
for title, authors, container title and issued dates. It does not host full
text and its public API does not expose cited-by counts, so both capabilities are
declared ``False`` instead of being faked.

Politeness: Crossref asks for a contact address and a descriptive User-Agent on
every request; ``ENZYME_X_LITERATURE_CONTACT_EMAIL`` is sent as ``mailto``.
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
from enzyme_x.literature.records import ProviderHit, WorkDates, WorkIdentifiers, WorkState

CROSSREF_BASE_URL = "https://api.crossref.org"

_SELECT = (
    "DOI,title,abstract,author,container-title,issued,published,published-online,"
    "published-print,type,is-referenced-by-count,reference-count,license,link,"
    "update-to,updated-by,relation,subject"
)


class CrossrefProvider(LiteratureProvider):
    """Official Crossref REST API (``/works``)."""

    name = "crossref"
    base_url = CROSSREF_BASE_URL
    capabilities = ProviderCapabilities(
        search=True,
        lookup=True,
        references=True,
        citations=False,
        full_text=False,
        versions=True,
        requires_contact_email=True,
        notes=[
            "bibliographic metadata and DOI resolution only",
            "no full text and no cited-by counts (Crossref does not publish them)",
        ],
    )

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        params = query.to_crossref_params()
        params["rows"] = max(1, min(limit, 100))
        params["select"] = _SELECT
        params["sort"] = "relevance"
        contact = getattr(self.settings, "literature_contact_email", None)
        if contact:
            params["mailto"] = contact
        payload = await self.client.get_json("/works", params=params)
        items = ((payload or {}).get("message") or {}).get("items") or []
        hits: list[ProviderHit] = []
        for item in items:
            if isinstance(item, dict):
                hit = self._hit(item)
                if hit is not None:
                    hits.append(hit)
        return hits

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        doi = identifiers.doi or (identifiers.crossref_id if identifiers.crossref_id else None)
        if not doi:
            return None
        payload = await self.client.get_json(f"/works/{quote(str(doi), safe='')}")
        message = (payload or {}).get("message") if isinstance(payload, dict) else None
        if not isinstance(message, dict):
            return None
        return self._hit(message)

    async def references(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        identifiers = work.identifiers if isinstance(work, ProviderHit) else work
        if not identifiers.doi:
            return []
        payload = await self.client.get_json(
            f"/works/{quote(identifiers.doi, safe='')}", params={"select": "reference"}
        )
        message = (payload or {}).get("message") or {}
        references: list[WorkIdentifiers] = []
        for item in message.get("reference") or []:
            if not isinstance(item, dict):
                continue
            doi = item.get("DOI")
            if doi:
                references.append(WorkIdentifiers(doi=doi))
        return references

    # -- parsing -------------------------------------------------------------
    def _hit(self, item: dict[str, Any]) -> ProviderHit | None:
        doi = item.get("DOI")
        title = _first(item.get("title"))
        authors = [
            _author_name(author) for author in item.get("author") or [] if isinstance(author, dict)
        ]
        authors = [name for name in authors if name]
        dates = WorkDates(
            published=_date(item.get("issued")),
            online=_date(item.get("published-online")),
            version=_date(item.get("published-print")),
            updated=_date(item.get("indexed")),
        )
        labels = [str(item.get("type") or "")]
        states = _states(item, labels)
        licenses = [
            str(entry.get("URL"))
            for entry in item.get("license") or []
            if isinstance(entry, dict) and entry.get("URL")
        ]
        provider_id = str(doi or item.get("URL") or title or "unknown")
        return self.hit(
            provider_id=provider_id,
            raw=item,
            identifiers=WorkIdentifiers(
                doi=doi,
                crossref_id=str(item.get("URL") or doi) if (item.get("URL") or doi) else None,
            ),
            title=title,
            abstract=strip_markup(item.get("abstract")),
            authors=authors,
            journal=_first(item.get("container-title")),
            year=year_from_date_parts(item.get("issued")),
            dates=dates,
            states=states,
            publication_type=str(item.get("type") or "") or None,
            license=licenses[0] if licenses else None,
            citation_count=_int(item.get("is-referenced-by-count")),
            reference_count=_int(item.get("reference-count")),
            references=[
                WorkIdentifiers(doi=str(ref.get("DOI")))
                for ref in item.get("reference") or []
                if isinstance(ref, dict) and ref.get("DOI")
            ],
            url=f"https://doi.org/{doi}" if doi else None,
        )


def _first(value: Any) -> str | None:
    if isinstance(value, list):
        return str(value[0]) if value else None
    if value is None:
        return None
    return str(value)


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _date(value: Any) -> Any:
    year = year_from_date_parts(value)
    if year is None:
        return None
    from datetime import date

    parts = value["date-parts"][0]
    month = int(parts[1]) if len(parts) > 1 and parts[1] else 1
    day = int(parts[2]) if len(parts) > 2 and parts[2] else 1
    try:
        return date(year, month, day)
    except ValueError:
        return date(year, 1, 1)


def _author_name(author: dict[str, Any]) -> str:
    family = author.get("family")
    given = author.get("given")
    if family and given:
        return f"{given} {family}"
    if family:
        return str(family)
    return str(author.get("name") or "")


def _states(item: dict[str, Any], labels: list[str]) -> list[WorkState]:
    states: list[WorkState] = []
    if str(item.get("type") or "").lower() in {"posted-content", "preprint"}:
        states.append(WorkState.PREPRINT)
    else:
        states.append(WorkState.PEER_REVIEWED)
    for key in ("updated-by", "update-to"):
        for relation in item.get(key) or []:
            if not isinstance(relation, dict):
                continue
            kind = str(relation.get("type") or "").lower()
            if key == "updated-by" and "retraction" in kind:
                states.append(WorkState.RETRACTION)
            elif key == "updated-by" and ("correction" in kind or "erratum" in kind):
                states.append(WorkState.CORRECTION)
            elif key == "updated-by" and "concern" in kind:
                states.append(WorkState.EXPRESSION_OF_CONCERN)
    seen: list[WorkState] = []
    for state in states:
        if state not in seen:
            seen.append(state)
    return seen


__all__ = ["CROSSREF_BASE_URL", "CrossrefProvider"]
