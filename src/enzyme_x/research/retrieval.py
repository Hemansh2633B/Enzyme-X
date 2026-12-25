"""Targeted literature retrieval (Phase 4 §8).

The researcher agent plans queries; execution goes through a small sync
searcher protocol so tests inject deterministic fakes while production
uses the Phase 1 Europe PMC adapter. Results are deduplicated against
already-stored publications and earlier searches in the same session;
new publications are ingested as *metadata* through the Phase 1
ingestion service (never as experimental measurements).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Protocol, runtime_checkable

from sqlalchemy.orm import Session

from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.services.ingestion import IngestionService


@runtime_checkable
class LiteratureSearcher(Protocol):
    provider_name: str

    def search(self, query: str, *, limit: int) -> list[PublicationRecord]: ...


def _run_coro(coro: Any) -> Any:
    """Run a coroutine from sync code, isolating it in a fresh thread when
    an event loop is already running in the calling thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result: dict[str, Any] = {}

    def _target() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


class EuropePMCSearcher:
    """Bounded Europe PMC search via the Phase 1 adapter."""

    provider_name = "europe_pmc"

    def __init__(self, adapter: Any = None) -> None:
        self._adapter = adapter

    @property
    def adapter(self) -> Any:
        if self._adapter is None:
            from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter

            self._adapter = EuropePMCAdapter()
        return self._adapter

    async def _search_async(self, query: str, limit: int) -> list[PublicationRecord]:
        page = await self.adapter.search_page(query, page_size=max(1, min(limit, 100)))
        return list(page.results)

    def search(self, query: str, *, limit: int) -> list[PublicationRecord]:
        records = _run_coro(self._search_async(query, limit))
        return list(records or [])[:limit]


class FakeSearcher:
    """Deterministic searcher for tests: query -> records or callable."""

    provider_name = "fake"

    def __init__(self, mapping: dict[str, Any] | None = None, *, handler: Any = None) -> None:
        self.mapping = dict(mapping or {})
        self.handler = handler
        self.calls: list[str] = []

    def search(self, query: str, *, limit: int) -> list[PublicationRecord]:
        self.calls.append(query)
        if self.handler is not None:
            return list(self.handler(query, limit))[:limit]
        for key, records in self.mapping.items():
            if key.lower() in query.lower():
                return list(records)[:limit]
        return []


def publication_identity(record: PublicationRecord) -> str:
    if record.doi:
        return f"doi:{record.doi.lower()}"
    if record.pmid:
        return f"pmid:{record.pmid}"
    if record.pmcid:
        return f"pmcid:{record.pmcid}"
    title = " ".join((record.title or "").lower().split())
    return f"title:{title}:{record.publication_year or ''}"


def existing_publication_identities(session: Session) -> set[str]:
    from enzyme_x.database.models import Publication

    identities: set[str] = set()
    for pub in session.query(Publication).all():
        if pub.doi:
            identities.add(f"doi:{pub.doi.lower()}")
        if pub.pmid:
            identities.add(f"pmid:{pub.pmid}")
        if pub.pmcid:
            identities.add(f"pmcid:{pub.pmcid}")
        if pub.title:
            title = " ".join(pub.title.lower().split())
            identities.add(f"title:{title}:{pub.publication_year or ''}")
    return identities


def rank_publications(
    records: list[PublicationRecord], *, query_terms: list[str]
) -> list[PublicationRecord]:
    """Deterministic relevance ranking (primary research first)."""

    def score(record: PublicationRecord) -> tuple[int, float, int]:
        haystack = f"{record.title or ''} {record.abstract or ''}".lower()
        hits = sum(1 for term in query_terms if term and term.lower() in haystack)
        has_doi = 1 if record.doi else 0
        year = record.publication_year or 0
        return (hits, float(has_doi), year)

    return sorted(records, key=score, reverse=True)


def ingest_new_publications(session: Session, records: list[PublicationRecord]) -> dict[str, Any]:
    """Ingest publication metadata (only) for records not already stored.

    Returns {ingested: [Publication ORM...], new_count, duplicate_count}.
    """
    ingestion = IngestionService(session)
    existing = existing_publication_identities(session)
    ingested = []
    duplicates = 0
    seen_in_batch: set[str] = set()
    for record in records:
        identity = publication_identity(record)
        if identity in existing or identity in seen_in_batch:
            duplicates += 1
            continue
        seen_in_batch.add(identity)
        result = ingestion.upsert_publication(record)
        row = result[0] if isinstance(result, tuple) else result
        if row is not None:
            ingested.append(row)
            existing.add(identity)
    session.commit()
    return {"ingested": ingested, "new_count": len(ingested), "duplicate_count": duplicates}
