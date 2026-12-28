"""Unpaywall adapter: open-access locations for a DOI (optional source).

Unpaywall requires an email address on every request, so this provider is
*off* unless ``ENZYME_X_UNPAYWALL_EMAIL`` is configured. It answers one
question — "is there a legitimate open-access copy of this DOI, and under which
licence" — and it never searches: Unpaywall indexes OA locations, it is not a
bibliographic search engine.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from enzyme_x.literature.providers.base import LiteratureProvider, ProviderCapabilities
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import FullTextRoute, ProviderHit, WorkIdentifiers

UNPAYWALL_BASE_URL = "https://api.unpaywall.org"


class UnpaywallProvider(LiteratureProvider):
    """Official Unpaywall API (``/v2/{doi}``)."""

    name = "unpaywall"
    base_url = UNPAYWALL_BASE_URL
    capabilities = ProviderCapabilities(
        search=False,
        lookup=True,
        references=False,
        citations=False,
        full_text=True,
        versions=False,
        requires_contact_email=True,
        notes=[
            "requires a contact email (Unpaywall's API terms)",
            "reports legitimate open-access locations only; never bypasses a paywall",
        ],
    )
    requires = ("unpaywall_email",)

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        _ = (query, limit)
        return []

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        if not identifiers.doi:
            return None
        email = getattr(self.settings, "unpaywall_email", None)
        if not email:
            return None
        payload = await self.client.get_json(
            f"/v2/{quote(identifiers.doi, safe='')}", params={"email": email}
        )
        if not isinstance(payload, dict):
            return None
        return self._hit(payload)

    async def oa_routes(self, identifiers: WorkIdentifiers) -> list[FullTextRoute]:
        hit = await self.get(identifiers)
        return hit.full_text_routes if hit is not None else []

    def _hit(self, payload: dict[str, Any]) -> ProviderHit | None:
        doi = payload.get("doi")
        if not doi:
            return None
        routes: list[FullTextRoute] = []
        for location in payload.get("oa_locations") or []:
            if not isinstance(location, dict):
                continue
            url = location.get("url_for_pdf") or location.get("url")
            if not url:
                continue
            routes.append(
                FullTextRoute(
                    kind="pdf" if location.get("url_for_pdf") else "html",
                    url=str(url),
                    provider=self.name,
                    is_open_access=bool(payload.get("is_oa")),
                    license=location.get("license"),
                    reuse_allowed=bool(location.get("license")) and bool(payload.get("is_oa")),
                    note=f"host_type={location.get('host_type') or 'unknown'}",
                )
            )
        best = payload.get("best_oa_location") or {}
        return self.hit(
            provider_id=str(doi),
            raw=payload,
            identifiers=WorkIdentifiers(doi=str(doi)),
            title=payload.get("title"),
            journal=payload.get("journal_name"),
            year=_year(payload),
            is_open_access=bool(payload.get("is_oa")),
            license=(best or {}).get("license") if isinstance(best, dict) else None,
            full_text_routes=routes,
            url=f"https://doi.org/{doi}",
        )


def _year(payload: dict[str, Any]) -> int | None:
    raw = payload.get("year")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


__all__ = ["UNPAYWALL_BASE_URL", "UnpaywallProvider"]
