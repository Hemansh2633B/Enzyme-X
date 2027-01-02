"""Conservative publication-year recovery for Phase 2.

This module deliberately does not repair literature metadata by guessing.  It
looks up rows whose year is NULL, accepts a year only from a provider response,
and never replaces a value that is already present.  Every successful write
has a provenance row containing the provider payload and retrieval time.

The function is asynchronous because the existing provider adapters are
asynchronous.  Provider errors are data in the returned report: a failed
provider is recorded and the next provider may still resolve the row.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.database.models import Publication
from enzyme_x.literature.providers.base import LiteratureProvider
from enzyme_x.literature.records import ProviderHit, WorkIdentifiers
from enzyme_x.services.ingestion import IngestionService


def missing_year_publications(session: Session, *, limit: int | None = None) -> list[Publication]:
    """Return only publications whose year is missing, in stable order."""
    statement = (
        select(Publication).where(Publication.publication_year.is_(None)).order_by(Publication.id)
    )
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        statement = statement.limit(limit)
    return list(session.scalars(statement).all())


def _identifiers(publication: Publication) -> WorkIdentifiers:
    return WorkIdentifiers(
        doi=publication.doi,
        pmid=publication.pmid,
        pmcid=publication.pmcid,
    )


def _error(provider: str, exc: Exception) -> dict[str, str]:
    return {"provider": provider, "error": f"{type(exc).__name__}: {exc}"}


def _row(
    publication: Publication,
    *,
    status: str,
    year: int | None = None,
    provider: str | None = None,
    errors: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "publication_id": publication.id,
        "doi": publication.doi,
        "pmid": publication.pmid,
        "pmcid": publication.pmcid,
        "status": status,
        "year": year,
        "provider": provider,
        "errors": errors or [],
    }


def _record_hit(
    session: Session,
    publication: Publication,
    hit: ProviderHit,
    *,
    dry_run: bool,
) -> bool:
    """Fill a still-NULL year and attach its source response to provenance."""
    if publication.publication_year is not None or hit.year is None:
        return False
    if not dry_run:
        publication.publication_year = hit.year
        IngestionService(session).add_provenance(
            entity_type="publication",
            entity_id=publication.id,
            source_name=hit.provider,
            source_record_id=hit.provider_id,
            source_url=hit.url,
            raw_payload=hit.raw_payload,
            normalized={"publication_year": hit.year},
            checksum_data=hit.raw_payload
            if hit.raw_payload is not None
            else {"provider": hit.provider, "publication_year": hit.year},
            retrieved_at=hit.retrieved_at,
        )
        session.flush()
    return True


async def recover_missing_publication_years(
    session: Session,
    providers: Sequence[LiteratureProvider],
    *,
    dry_run: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Resolve missing years without overwriting any existing metadata.

    A row is considered recovered when a provider returns a non-null year.  If
    all providers fail, the row is reported as ``blocked`` and the exception
    text is retained.  If providers simply have no record/year, it is reported
    as ``unresolved``.  ``dry_run`` performs lookups but makes no database
    writes and does not commit.
    """
    candidates = missing_year_publications(session, limit=limit)
    rows: list[dict[str, Any]] = []
    recovered = 0
    provider_error_count = 0

    for publication in candidates:
        # Re-check immediately before writing: another writer may have filled
        # the value while a provider request was in flight.
        if publication.publication_year is not None:
            rows.append(
                _row(publication, status="already_present", year=publication.publication_year)
            )
            continue
        if not any((publication.doi, publication.pmid, publication.pmcid)):
            rows.append(_row(publication, status="no_identifier"))
            continue

        identifiers = _identifiers(publication)
        errors: list[dict[str, str]] = []
        resolved: ProviderHit | None = None
        resolved_by: str | None = None
        for provider in providers:
            if not provider.capabilities.lookup:
                continue
            try:
                hit = await provider.get(identifiers)
            except Exception as exc:  # noqa: BLE001 - report provider failures per row
                errors.append(_error(provider.name, exc))
                provider_error_count += 1
                continue
            if hit is not None and hit.year is not None:
                resolved = hit
                resolved_by = provider.name
                break

        if resolved is None or resolved_by is None:
            status = "blocked" if errors else "unresolved"
            rows.append(_row(publication, status=status, errors=errors))
            continue

        wrote_year = _record_hit(session, publication, resolved, dry_run=dry_run)
        # Dry runs never write, so a resolved missing value is only a proposal.
        if dry_run:
            rows.append(
                _row(
                    publication,
                    status="would_recover",
                    year=resolved.year,
                    provider=resolved_by,
                    errors=errors,
                )
            )
        elif wrote_year:
            recovered += 1
            rows.append(
                _row(
                    publication,
                    status="recovered",
                    year=resolved.year,
                    provider=resolved_by,
                    errors=errors,
                )
            )
        else:
            rows.append(
                _row(
                    publication,
                    status="already_present",
                    year=publication.publication_year,
                    errors=errors,
                )
            )

    if not dry_run and recovered:
        session.commit()

    unresolved = sum(row["status"] in {"unresolved", "no_identifier"} for row in rows)
    blocked = sum(row["status"] == "blocked" for row in rows)
    would_recover = sum(row["status"] == "would_recover" for row in rows)
    status = "blocked" if blocked else ("incomplete" if unresolved else "ok")
    return {
        "status": status,
        "dry_run": dry_run,
        "candidate_count": len(candidates),
        "recovered_count": recovered,
        "would_recover_count": would_recover,
        "unresolved_count": unresolved,
        "blocked_count": blocked,
        "provider_error_count": provider_error_count,
        "rows": rows,
    }


__all__ = ["missing_year_publications", "recover_missing_publication_years"]
