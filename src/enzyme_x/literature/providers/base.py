"""Provider contract for federated literature search.

A provider is a thin, honest adapter over one official API. It normalises one
provider's payload into :class:`ProviderHit` and declares what it can actually
do (search, lookup, references, citations, full text). Capabilities are data, not
prose: a caller can see that Crossref cannot return full text before it asks.

Every provider uses :class:`~enzyme_x.sources.base.HttpSourceClient`, so it
inherits retry/backoff, conditional-request caching, redirect SSRF checks and the
identifiable User-Agent. No provider scrapes HTML pages when the service
publishes an API, and none bypasses a paywall.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import Field

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.identifiers import content_checksum
from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import (
    FullTextRoute,
    LiteratureModel,
    ProviderHit,
    WorkDates,
    WorkIdentifiers,
    WorkState,
)
from enzyme_x.logging import get_logger
from enzyme_x.sources.base import HttpSourceClient

logger = get_logger(__name__)


class ProviderError(RuntimeError):
    """A provider failed in a way the caller should report, not crash on."""


class ProviderCapabilities(LiteratureModel):
    """What this provider can actually do."""

    search: bool = True
    lookup: bool = True
    references: bool = False
    citations: bool = False
    full_text: bool = False
    versions: bool = False
    requires_credentials: bool = False
    requires_contact_email: bool = False
    notes: list[str] = Field(default_factory=list)


class LiteratureProvider(ABC):
    """One official bibliographic API."""

    name: str = "unknown"
    base_url: str = ""
    capabilities = ProviderCapabilities()
    requires: tuple[str, ...] = ()
    """Settings attribute names that must be set before this provider runs."""

    def __init__(
        self,
        client: HttpSourceClient | None = None,
        *,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        else:
            http_client = None
            if transport is not None:
                http_client = httpx.AsyncClient(
                    base_url=self.base_url,
                    transport=transport,
                    timeout=timeout or self.settings.request_timeout,
                    headers={"Accept": "application/json"},
                )
            self.client = HttpSourceClient(
                self.base_url,
                settings=self.settings,
                use_cache=transport is None,
                client=http_client,
            )

    # -- lifecycle -----------------------------------------------------------
    async def close(self) -> None:
        await self.client.close()

    async def __aenter__(self) -> LiteratureProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # -- contract ------------------------------------------------------------
    @abstractmethod
    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        """Return up to ``limit`` hits for a planned query."""

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        """Look up one work by any identifier this provider understands."""
        _ = identifiers
        return None

    async def references(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        _ = work
        return []

    async def citations(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        _ = work
        return []

    async def oa_routes(self, identifiers: WorkIdentifiers) -> list[FullTextRoute]:
        _ = identifiers
        return []

    async def health_check(self) -> bool:
        try:
            await self.search(_probe_query(), limit=1)
            return True
        except Exception as exc:  # noqa: BLE001 - health checks never raise
            logger.warning("%s health check failed: %s", self.name, exc)
            return False

    # -- helpers -------------------------------------------------------------
    def hit(
        self,
        *,
        provider_id: str,
        raw: dict[str, Any] | None = None,
        title: str | None = None,
        abstract: str | None = None,
        authors: list[str] | None = None,
        journal: str | None = None,
        year: int | None = None,
        dates: WorkDates | None = None,
        states: list[WorkState] | None = None,
        identifiers: WorkIdentifiers | None = None,
        publication_type: str | None = None,
        is_open_access: bool | None = None,
        license: str | None = None,
        full_text_routes: list[FullTextRoute] | None = None,
        citation_count: int | None = None,
        reference_count: int | None = None,
        references: list[WorkIdentifiers] | None = None,
        citations: list[WorkIdentifiers] | None = None,
        url: str | None = None,
    ) -> ProviderHit:
        """Build a hit with retrieval time and payload checksum attached."""
        return ProviderHit(
            provider=self.name,
            provider_id=provider_id,
            identifiers=identifiers or WorkIdentifiers(),
            title=title,
            abstract=abstract,
            authors=authors or [],
            journal=journal,
            year=year,
            dates=dates or WorkDates(),
            states=states or [],
            publication_type=publication_type,
            is_open_access=is_open_access,
            license=license,
            full_text_routes=full_text_routes or [],
            citation_count=citation_count,
            reference_count=reference_count,
            references=references or [],
            citations=citations or [],
            url=url,
            retrieved_at=datetime.now(UTC),
            payload_checksum=content_checksum(raw) if raw is not None else None,
            raw_payload=raw,
        )


def _probe_query() -> PlannedQuery:
    return PlannedQuery(raw="PETase", free_text="PETase")


_JATS_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


def strip_markup(text: str | None) -> str | None:
    """Remove JATS/HTML markup from an abstract without rewriting the words."""
    if not text:
        return None
    cleaned = _JATS_TAG.sub(" ", str(text))
    cleaned = (
        cleaned.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&#x000a0;", " ")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
    )
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    return cleaned or None


def year_from_date_parts(value: Any) -> int | None:
    """Crossref date-parts → year."""
    try:
        parts = value["date-parts"][0]
        return int(parts[0]) if parts else None
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def state_from_labels(labels: list[str]) -> list[WorkState]:
    """Map publication-type labels to publication states."""
    states: list[WorkState] = []
    for label in labels:
        lowered = str(label).lower()
        if (
            "retraction of publication" in lowered
            or lowered == "retraction"
            or "retracted publication" in lowered
            or "retracted" in lowered
        ):
            state = WorkState.RETRACTION
        elif "expression of concern" in lowered:
            state = WorkState.EXPRESSION_OF_CONCERN
        elif "published erratum" in lowered or "erratum" in lowered or "correction" in lowered:
            state = WorkState.CORRECTION
        elif "preprint" in lowered or "posted-content" in lowered:
            state = WorkState.PREPRINT
        elif "journal article" in lowered or "article" in lowered or "review" in lowered:
            state = WorkState.PEER_REVIEWED
        else:
            continue
        if state not in states:
            states.append(state)
    return states


def hit_from_publication_record(
    record: PublicationRecord, *, provider: str, extra_states: list[WorkState] | None = None
) -> ProviderHit:
    """Adapt an existing :class:`PublicationRecord` (Europe PMC) into a hit."""
    identifiers = WorkIdentifiers(
        doi=record.doi,
        pmid=record.pmid,
        pmcid=record.pmcid,
    )
    labels: list[str] = []
    if record.publication_type:
        labels.append(record.publication_type.value)
    payload = record.raw_payload or {}
    for key in ("pubTypeList", "pubType"):
        value = payload.get(key)
        if isinstance(value, dict):
            labels.extend(str(item) for item in value.get("pubType") or [])
        elif isinstance(value, list):
            labels.extend(str(item) for item in value)
    states = state_from_labels(labels)
    for state in extra_states or []:
        if state not in states:
            states.append(state)
    return ProviderHit(
        provider=provider,
        provider_id=record.source_id or identifiers.doi or identifiers.pmid or "unknown",
        identifiers=identifiers,
        title=record.title,
        abstract=record.abstract,
        authors=list(record.authors),
        journal=record.journal,
        year=record.publication_year,
        states=states,
        publication_type=record.publication_type.value,
        is_open_access=record.is_open_access,
        full_text_routes=_routes_from_record(record),
        url=record.source_url,
        retrieved_at=record.retrieved_at,
        payload_checksum=content_checksum(record.raw_payload)
        if record.raw_payload is not None
        else None,
        raw_payload=record.raw_payload,
    )


def _routes_from_record(record: PublicationRecord) -> list[FullTextRoute]:
    routes: list[FullTextRoute] = []
    if record.pmcid:
        routes.append(
            FullTextRoute(
                kind="jats_xml",
                url=f"https://www.ebi.ac.uk/europepmc/webservices/rest/{record.pmcid}/fullTextXML",
                provider="europe_pmc",
                is_open_access=bool(record.is_open_access),
                reuse_allowed=bool(record.is_open_access),
                note="Europe PMC open-access full text XML",
            )
        )
    if record.full_text_url and record.is_open_access:
        routes.append(
            FullTextRoute(
                kind="html",
                url=record.full_text_url,
                provider="europe_pmc",
                is_open_access=True,
                reuse_allowed=True,
            )
        )
    return routes


__all__ = [
    "LiteratureProvider",
    "ProviderCapabilities",
    "ProviderError",
    "hit_from_publication_record",
    "state_from_labels",
    "strip_markup",
    "year_from_date_parts",
]
