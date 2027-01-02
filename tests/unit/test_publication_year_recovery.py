"""WP1 recovery is conservative, auditable, and safe to test offline."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from enzyme_x.database.models import DataProvenance, Publication
from enzyme_x.literature.providers.base import LiteratureProvider, ProviderCapabilities
from enzyme_x.literature.records import ProviderHit, WorkIdentifiers
from enzyme_x.literature.recovery import recover_missing_publication_years


class StubProvider(LiteratureProvider):
    """A provider with scripted lookup results; no HTTP client is constructed."""

    def __init__(self, name: str, *, year: int | None, error: Exception | None = None) -> None:
        self.name = name
        self.capabilities = ProviderCapabilities(lookup=True)
        self.year = year
        self.error = error
        self.calls: list[WorkIdentifiers] = []

    async def search(self, query: Any, *, limit: int) -> list[ProviderHit]:
        _ = query, limit
        return []

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        self.calls.append(identifiers)
        if self.error is not None:
            raise self.error
        if not identifiers.doi:
            return None
        return ProviderHit(
            provider=self.name,
            provider_id=identifiers.doi,
            identifiers=identifiers,
            year=self.year,
            raw_payload={"DOI": identifiers.doi, "year": self.year},
            retrieved_at=datetime(2027, 1, 1, tzinfo=UTC),
        )


def _publication(identifier: str, doi: str, year: int | None) -> Publication:
    return Publication(
        id=identifier,
        doi=doi,
        title=identifier,
        authors=[],
        publication_type="other",
        publication_year=year,
        source="synthetic_test",
    )


async def test_recovers_only_missing_year_and_records_provenance(db) -> None:
    missing = _publication("missing", "10.0000/missing", None)
    present = _publication("present", "10.0000/present", 2001)
    db.add_all([missing, present])
    db.commit()
    provider = StubProvider("crossref", year=2024)

    report = await recover_missing_publication_years(db, [provider])

    assert report["status"] == "ok"
    assert report["candidate_count"] == 1
    assert report["recovered_count"] == 1
    assert missing.publication_year == 2024
    assert present.publication_year == 2001
    provenance = db.scalar(select(DataProvenance).where(DataProvenance.entity_id == missing.id))
    assert provenance is not None
    assert provenance.source_name == "crossref"
    assert provenance.raw_payload == {"DOI": "10.0000/missing", "year": 2024}
    assert len(provider.calls) == 1


async def test_provider_failure_is_reported_and_fallback_can_recover(db) -> None:
    publication = _publication("fallback", "10.0000/fallback", None)
    db.add(publication)
    db.commit()
    broken = StubProvider("crossref", year=None, error=RuntimeError("offline"))
    fallback = StubProvider("europe_pmc", year=2019)

    report = await recover_missing_publication_years(db, [broken, fallback])

    assert publication.publication_year == 2019
    assert report["recovered_count"] == 1
    assert report["provider_error_count"] == 1
    assert report["rows"][0]["provider"] == "europe_pmc"
    assert report["rows"][0]["errors"][0]["provider"] == "crossref"
    assert "offline" in report["rows"][0]["errors"][0]["error"]


async def test_dry_run_does_not_write_or_commit(db) -> None:
    publication = _publication("dry", "10.0000/dry", None)
    db.add(publication)
    db.commit()
    provider = StubProvider("crossref", year=2020)

    report = await recover_missing_publication_years(db, [provider], dry_run=True)

    assert report["status"] == "ok"
    assert report["rows"][0]["status"] == "would_recover"
    assert publication.publication_year is None
    assert db.scalar(select(DataProvenance)) is None


async def test_unresolved_row_has_no_invented_year(db) -> None:
    publication = _publication("unresolved", None, None)
    db.add(publication)
    db.commit()
    provider = StubProvider("crossref", year=2020)

    report = await recover_missing_publication_years(db, [provider])

    assert report["status"] == "incomplete"
    assert report["rows"][0]["status"] == "no_identifier"
    assert publication.publication_year is None
    assert provider.calls == []
