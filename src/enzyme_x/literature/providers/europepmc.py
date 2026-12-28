"""Europe PMC adapter (canonical connector, re-used by this layer).

Europe PMC remains the canonical open-literature connector it already was in
``enzyme_x.sources.europe_pmc``: this module only adapts its
:class:`~enzyme_x.core.schemas.PublicationRecord` output into a provider hit and
adds the reference/citation endpoints. The retrieval, caching, retry and
open-access rules live in the existing adapter — they are not re-implemented
here.

Full text is restricted to open-access articles. A record without
``isOpenAccess`` or ``inEPMC`` never advertises a full-text route.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from enzyme_x.core.identifiers import normalize_doi, normalize_pmcid, normalize_pmid
from enzyme_x.literature.providers.base import (
    LiteratureProvider,
    ProviderCapabilities,
    hit_from_publication_record,
)
from enzyme_x.literature.query import PlannedQuery
from enzyme_x.literature.records import ProviderHit, WorkIdentifiers, WorkState
from enzyme_x.sources.europe_pmc.client import EUROPEPMC_BASE_URL, EuropePMCAdapter


class EuropePMCProvider(LiteratureProvider):
    """Official Europe PMC REST service."""

    name = "europe_pmc"
    base_url = EUROPEPMC_BASE_URL
    capabilities = ProviderCapabilities(
        search=True,
        lookup=True,
        references=True,
        citations=True,
        full_text=True,
        versions=True,
        notes=[
            "open-access full text only; paywalled content is never retrieved",
            "reference and citation lists come from Europe PMC's own endpoints",
        ],
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._adapter = EuropePMCAdapter(client=self.client)

    async def search(self, query: PlannedQuery, *, limit: int) -> list[ProviderHit]:
        page = await self._adapter.search_page(
            query.to_europepmc(), page_size=max(1, min(limit, 100))
        )
        return [self._hit(record) for record in page.results]

    async def get(self, identifiers: WorkIdentifiers) -> ProviderHit | None:
        record = None
        if identifiers.pmcid:
            record = await self._adapter.get_by_doi(identifiers.pmcid)
        if record is None and identifiers.doi:
            record = await self._adapter.get_by_doi(identifiers.doi)
        if record is None and identifiers.pmid:
            record = await self._adapter.get_by_pmid(identifiers.pmid)
        return self._hit(record) if record is not None else None

    async def references(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        return await self._relations(work, "references")

    async def citations(self, work: ProviderHit | WorkIdentifiers) -> list[WorkIdentifiers]:
        return await self._relations(work, "citations")

    async def full_text_xml(self, pmcid: str) -> str:
        """Open-access JATS XML for a PMCID (delegates to the canonical adapter)."""
        return await self._adapter.get_full_text_xml(pmcid)

    async def _relations(
        self, work: ProviderHit | WorkIdentifiers, kind: str
    ) -> list[WorkIdentifiers]:
        source, identifier = _source_and_id(work)
        if not source or not identifier:
            return []
        payload = await self.client.get_json(
            f"/{quote(source, safe='')}/{quote(identifier, safe='')}/{kind}",
            params={"format": "json", "pageSize": 100},
        )
        lists = (payload or {}).get("referenceList") or (payload or {}).get("citationList") or {}
        items = lists.get("reference") or lists.get("citation") or []
        out: list[WorkIdentifiers] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            out.append(
                WorkIdentifiers(
                    doi=normalize_doi(item.get("doi")),
                    pmid=normalize_pmid(item.get("id"))
                    if str(item.get("id") or "").isdigit()
                    else None,
                    pmcid=normalize_pmcid(item.get("id"))
                    if str(item.get("source") or "").upper() == "PMC"
                    else None,
                )
            )
        return out

    def _hit(self, record: Any) -> ProviderHit:
        hit = hit_from_publication_record(record, provider=self.name)
        raw = record.raw_payload or {}
        extra: list[WorkState] = []
        corrections = raw.get("commentCorrectionList") or {}
        for entry in corrections.get("commentCorrection") or []:
            kind = str(entry.get("type") or "").lower() if isinstance(entry, dict) else ""
            if "retraction" in kind:
                extra.append(WorkState.RETRACTION)
            elif "correction" in kind or "erratum" in kind:
                extra.append(WorkState.CORRECTION)
            elif "concern" in kind:
                extra.append(WorkState.EXPRESSION_OF_CONCERN)
        if extra:
            for state in extra:
                if state not in hit.states:
                    hit.states.append(state)
        if not hit.states:
            hit.states.append(WorkState.PEER_REVIEWED)
        return hit


def _source_and_id(work: ProviderHit | WorkIdentifiers) -> tuple[str | None, str | None]:
    if isinstance(work, ProviderHit):
        raw = work.raw_payload or {}
        source = str(raw.get("source") or "").upper() or None
        identifier = str(raw.get("id") or work.provider_id or "") or None
        if not source:
            if work.identifiers.pmcid:
                return "PMC", work.identifiers.pmcid
            if work.identifiers.pmid:
                return "MED", work.identifiers.pmid
        return source, identifier
    if work.pmcid:
        return "PMC", work.pmcid
    if work.pmid:
        return "MED", work.pmid
    return None, None


__all__ = ["EuropePMCProvider"]
