"""The literature-intelligence facade.

Everything above this module (API, CLI, MCP tools, research agents) calls the
methods here, so there is one implementation of search, deduplication, ranking,
full text, version tracking, graph building and claim staging.

The service is synchronous from the outside and asynchronous inside: provider
I/O runs on a private event loop, and the caller (an MCP tool running in a worker
thread, a CLI command, a test) never needs to know that.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from pydantic import Field

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.identifiers import normalize_doi, normalize_pmcid, normalize_pmid
from enzyme_x.literature.dedup import dedupe_hits
from enzyme_x.literature.errors import LiteratureError, NoProviderError
from enzyme_x.literature.extraction import ExtractionResult, extract_claims
from enzyme_x.literature.fulltext import FullTextDocument, FullTextResolver, document_checksum
from enzyme_x.literature.graph import CitationGraph, build_citation_graph
from enzyme_x.literature.providers.base import ProviderHit
from enzyme_x.literature.providers.registry import ProviderSet, ProviderStatus, build_providers
from enzyme_x.literature.query import PlannedQuery, plan_query
from enzyme_x.literature.ranking import RankedWork, RerankerFn, rank_works, summarise_weights
from enzyme_x.literature.records import LiteratureModel, LiteratureWork, WorkIdentifiers
from enzyme_x.literature.versions import VersionSet, compare_work_versions, publication_versions
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

DEFAULT_LIMIT = 10
MAX_LIMIT = 50


class SearchResult(LiteratureModel):
    """Federated search outcome, with per-provider honesty about what ran."""

    query: dict[str, Any] = Field(default_factory=dict)
    works: list[RankedWork] = Field(default_factory=list)
    provider_status: list[dict[str, Any]] = Field(default_factory=list)
    provider_errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)

    def to_dict(self, *, include_details: bool = True) -> dict[str, Any]:
        return {
            "query": self.query,
            "count": len(self.works),
            "counts": self.counts,
            "works": [
                item.explain(rank=index)
                if include_details
                else {**item.work.to_summary(), "score": round(item.score, 6)}
                for index, item in enumerate(self.works, start=1)
            ],
            "provider_status": self.provider_status,
            "provider_errors": self.provider_errors,
            "warnings": self.warnings,
            "limitations": self.limitations,
            "ranking": summarise_weights(),
        }


def _run(coro: Any) -> Any:
    """Run a coroutine from sync code, isolating it when a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def identifiers_from(value: str | WorkIdentifiers | LiteratureWork) -> WorkIdentifiers:
    """Best-effort identifier parse of a user-supplied string."""
    if isinstance(value, LiteratureWork):
        return value.identifiers
    if isinstance(value, WorkIdentifiers):
        return value
    text = str(value or "").strip()
    if not text:
        raise LiteratureError("identifier is empty", code="invalid_identifier")
    lowered = text.lower()
    if lowered.startswith("pmc"):
        return WorkIdentifiers(pmcid=normalize_pmcid(text))
    if lowered.startswith("w") and lowered[1:].isdigit():
        return WorkIdentifiers(openalex_id=text)
    if lowered.startswith("10."):
        return WorkIdentifiers(doi=normalize_doi(text))
    if lowered.startswith("pmid:") or lowered.isdigit():
        return WorkIdentifiers(pmid=normalize_pmid(text.split(":")[-1]))
    if lowered.startswith("doi:"):
        return WorkIdentifiers(doi=normalize_doi(text.split(":", 1)[1]))
    return WorkIdentifiers(doi=normalize_doi(text))


class LiteratureService:
    """Federated literature access with deterministic governance."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        providers: ProviderSet | None = None,
        reranker: RerankerFn | None = None,
        resolver: FullTextResolver | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._injected = providers
        self._reranker = reranker
        self._resolver = resolver

    # -- provider lifecycle --------------------------------------------------
    def _providers(self, names: list[str] | None = None) -> ProviderSet:
        if self._injected is not None:
            return self._injected
        return build_providers(self.settings, enabled=names)

    async def _with_providers(self, names: list[str] | None, operation: Any) -> Any:
        providers = self._providers(names)
        try:
            return await operation(providers)
        finally:
            if self._injected is None:
                await providers.close()

    def provider_status(self) -> list[ProviderStatus]:
        return self._providers().statuses()

    # -- search --------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        providers: list[str] | None = None,
        rerank: bool | None = None,
    ) -> SearchResult:
        planned = plan_query(query)
        bounded = max(1, min(limit or self.settings.literature_max_results, MAX_LIMIT))
        reranker = self._reranker if rerank is None or rerank else None

        async def operation(provider_set: ProviderSet) -> SearchResult:
            if not provider_set.providers:
                raise NoProviderError(
                    "no literature provider is configured",
                    details={"skipped": [item.model_dump() for item in provider_set.skipped]},
                )
            hits, errors = await _search_all(provider_set, planned, bounded)
            works = dedupe_hits(hits)
            ranked = rank_works(
                works,
                terms=planned.search_terms(),
                query=planned.raw,
                reranker=reranker if self.settings.literature_model_rerank or rerank else None,
            )[:bounded]
            counts = {
                "hits": len(hits),
                "works": len(works),
                "returned": len(ranked),
                "retracted": sum(1 for item in ranked if item.work.is_retracted),
                "preprints": sum(1 for item in ranked if item.work.is_preprint),
            }
            limitations = [
                "abstracts and full text are treated as literature assertions, not measurements",
                "ranking is heuristic; every component is reported with the score",
            ]
            if not reranker:
                limitations.append("no model reranker is configured (deterministic ranking only)")
            return SearchResult(
                query=planned.explain(),
                works=ranked,
                provider_status=[item.model_dump() for item in provider_set.statuses()],
                provider_errors=errors,
                warnings=list(planned.notes),
                limitations=limitations,
                counts=counts,
            )

        return _run(self._with_providers(providers, operation))

    # -- single work ---------------------------------------------------------
    def get_publication(self, identifier: str) -> LiteratureWork:
        identifiers = identifiers_from(identifier)

        async def operation(provider_set: ProviderSet) -> LiteratureWork:
            hits, _errors = await _lookup_all(provider_set, identifiers)
            if not hits:
                raise LiteratureError(
                    f"no provider recognised {identifier!r}",
                    code="not_found",
                    details={"identifier": identifier},
                )
            return dedupe_hits(hits)[0]

        return _run(self._with_providers(None, operation))

    def _work(self, identifier: str) -> tuple[LiteratureWork, ProviderSet]:
        """Look a work up and keep the provider set alive for a follow-up call."""
        identifiers = identifiers_from(identifier)
        provider_set = self._providers()

        async def operation() -> LiteratureWork:
            hits, _errors = await _lookup_all(provider_set, identifiers)
            if not hits:
                raise LiteratureError(
                    f"no provider recognised {identifier!r}",
                    code="not_found",
                    details={"identifier": identifier},
                )
            return dedupe_hits(hits)[0]

        try:
            return _run(operation()), provider_set
        finally:
            if self._injected is None:
                _run(provider_set.close())

    # -- relations -----------------------------------------------------------
    def references(self, identifier: str, *, limit: int = 25) -> dict[str, Any]:
        return self._relations(identifier, "references", limit=limit)

    def citations(self, identifier: str, *, limit: int = 25) -> dict[str, Any]:
        return self._relations(identifier, "citations", limit=limit)

    def _relations(self, identifier: str, relation: str, *, limit: int) -> dict[str, Any]:
        work, provider_set = self._work(identifier)
        collected: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        async def operation() -> None:
            for provider in provider_set.providers:
                capability = provider.capabilities
                if relation == "references" and not capability.references:
                    continue
                if relation == "citations" and not capability.citations:
                    continue
                try:
                    items = await getattr(provider, relation)(work)
                except Exception as exc:  # noqa: BLE001 - report, do not fail the call
                    errors.append({"provider": provider.name, "error": str(exc)})
                    continue
                for item in items[:limit]:
                    collected.append(
                        {
                            **item.as_dict(),
                            "provider": provider.name,
                            "node_id": (item.identity_keys() or ["identifier:unknown"])[0],
                        }
                    )

        _run(operation())
        deduped: dict[str, dict[str, Any]] = {}
        for item in collected:
            deduped.setdefault(item["node_id"], item)
        capable = [
            provider.name
            for provider in provider_set.providers
            if (
                provider.capabilities.references
                if relation == "references"
                else provider.capabilities.citations
            )
        ]
        return {
            "work": work.to_summary(),
            "relation": relation,
            "count": len(deduped),
            "items": list(deduped.values())[:limit],
            "providers_used": capable,
            "errors": errors,
            "warnings": (
                []
                if capable
                else [f"no enabled provider exposes {relation}; nothing was retrieved"]
            ),
        }

    # -- versions ------------------------------------------------------------
    def publication_versions(self, identifier: str) -> VersionSet:
        work = self.get_publication(identifier)
        return publication_versions(work)

    def compare_versions(
        self, identifier: str, left_version_id: str, right_version_id: str
    ) -> dict[str, Any]:
        work = self.get_publication(identifier)
        return compare_work_versions(work, left_version_id, right_version_id)

    # -- full text -----------------------------------------------------------
    def full_text(
        self, identifier: str, *, max_chars: int | None = None, section: str | None = None
    ) -> dict[str, Any]:
        work = self.get_publication(identifier)
        if not work.identifiers.pmcid:
            raise LiteratureError(
                "no open-access full text: the work has no PMCID",
                code="not_open_access",
                details={
                    "identifier": identifier,
                    "states": [state.value for state in work.states],
                },
            )
        resolver = self._resolver or FullTextResolver()
        document: FullTextDocument = _run(
            resolver.fetch(
                pmcid=work.identifiers.pmcid,
                doi=work.identifiers.doi,
                work_id=work.work_id,
                license=work.license,
            )
        )
        paragraphs = document.paragraphs()
        if section:
            lowered = section.lower()
            paragraphs = [item for item in paragraphs if (item.section or "").lower() == lowered]
        budget = max_chars or 200_000
        payload: list[dict[str, Any]] = []
        used = 0
        truncated = False
        for paragraph in paragraphs:
            if used + len(paragraph.text) > budget:
                truncated = True
                break
            used += len(paragraph.text)
            payload.append(
                {
                    "index": paragraph.index,
                    "section": paragraph.section,
                    "xpath": paragraph.xpath,
                    "kind": paragraph.kind,
                    "text": paragraph.text,
                }
            )
        return {
            "work": work.to_summary(),
            "document": document.summary(),
            "document_checksum": document_checksum(document),
            "paragraphs": payload,
            "truncated": truncated,
            "parameters": {"section": section, "max_chars": budget},
            "warnings": (
                []
                if work.is_open_access
                else ["open-access status was not confirmed by every provider"]
            ),
        }

    # -- extraction ----------------------------------------------------------
    def extract_claim_candidates(
        self,
        identifier: str,
        *,
        max_claims: int | None = None,
        section: str | None = None,
        protein_accession: str | None = None,
        model_proposals: list[dict[str, Any]] | None = None,
        model_name: str | None = None,
        prompt_version: str | None = None,
    ) -> tuple[ExtractionResult, LiteratureWork, FullTextDocument, VersionSet]:
        """Deterministic (or advisory model-assisted) candidates for one work."""
        work = self.get_publication(identifier)
        versions = publication_versions(work)
        if work.is_retracted:
            raise LiteratureError(
                "the work is retracted; extraction is blocked",
                code="retracted_source",
                details={
                    "work_id": work.work_id,
                    "versions": [v.version_id for v in versions.versions],
                },
            )
        if not work.identifiers.pmcid:
            raise LiteratureError(
                "extraction needs open-access full text and this work has no PMCID",
                code="not_open_access",
                details={"work_id": work.work_id},
            )
        resolver = self._resolver or FullTextResolver()
        document = _run(
            resolver.fetch(
                pmcid=work.identifiers.pmcid,
                doi=work.identifiers.doi,
                work_id=work.work_id,
                license=work.license,
            )
        )
        budget = max_claims or self.settings.literature_max_claims
        if model_proposals:
            from enzyme_x.literature.extraction import accept_model_proposals

            result = accept_model_proposals(
                document,
                model_proposals,
                model_name=model_name or "unspecified",
                prompt_version=prompt_version or "unspecified",
                protein_accession=protein_accession,
            )
        else:
            result = extract_claims(
                document,
                max_claims=budget,
                protein_accession=protein_accession,
                section_filter=section,
            )
        return result, work, document, versions

    # -- graph ---------------------------------------------------------------
    def citation_graph(
        self,
        identifier: str,
        *,
        depth: int = 1,
        max_nodes: int | None = None,
        include_references: bool = True,
        include_citations: bool = True,
    ) -> CitationGraph:
        work = self.get_publication(identifier)
        provider_set = self._providers()
        bounded_depth = max(0, min(depth, 2))
        nodes = max_nodes or self.settings.literature_max_graph_nodes
        try:
            return _run(
                build_citation_graph(
                    [work],
                    provider_set,
                    depth=bounded_depth,
                    max_nodes=nodes,
                    include_references=include_references,
                    include_citations=include_citations,
                )
            )
        finally:
            if self._injected is None:
                _run(provider_set.close())

    # -- dossier -------------------------------------------------------------
    def dossier(self, query: str, *, limit: int = 5, graph: bool = False) -> dict[str, Any]:
        """A cited evidence dossier: ranked works, versions, conflicts, graph."""
        search = self.search(query, limit=limit)
        entries: list[dict[str, Any]] = []
        for ranked in search.works:
            versions = publication_versions(ranked.work)
            entries.append(
                {
                    "work": ranked.work.to_detail(),
                    "score": round(ranked.score, 6),
                    "score_components": [
                        {
                            "name": component.name,
                            "contribution": round(component.contribution, 4),
                            "why": component.explanation,
                        }
                        for component in ranked.components
                    ],
                    "versions": versions.to_dict(),
                    "flags": list(ranked.warnings),
                }
            )
        graph_payload = None
        if graph and search.works:
            top = search.works[0].work
            if top.identifiers.doi or top.identifiers.pmid or top.identifiers.pmcid:
                graph_payload = self.citation_graph(
                    str(top.identifiers.doi or top.identifiers.pmid or top.identifiers.pmcid),
                    depth=1,
                ).to_dict()
        return {
            "query": search.query,
            "generated_at": _now(),
            "entries": entries,
            "counts": search.counts,
            "provider_status": search.provider_status,
            "graph": graph_payload,
            "warnings": [
                *search.warnings,
                "every statement in this dossier must be cited with the identifiers above",
                "claims from these works are candidates only; EGIR verification decides",
            ],
            "ranking": summarise_weights(),
        }


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


async def _search_all(
    providers: ProviderSet, query: PlannedQuery, limit: int
) -> tuple[list[ProviderHit], list[dict[str, str]]]:
    async def call(provider: Any) -> list[ProviderHit]:
        timeout = float(getattr(provider.settings, "literature_timeout_seconds", 20.0))
        return list(await asyncio.wait_for(provider.search(query, limit=limit), timeout=timeout))

    tasks = [call(provider) for provider in providers.providers if provider.capabilities.search]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    hits: list[ProviderHit] = []
    errors: list[dict[str, str]] = []
    for provider, result in zip(
        [item for item in providers.providers if item.capabilities.search], results, strict=False
    ):
        if isinstance(result, BaseException):
            errors.append(
                {"provider": provider.name, "error": f"{type(result).__name__}: {result}"}
            )
            continue
        hits.extend(result)
    return hits, errors


async def _lookup_all(
    providers: ProviderSet, identifiers: WorkIdentifiers
) -> tuple[list[ProviderHit], list[dict[str, str]]]:
    async def call(provider: Any) -> ProviderHit | None:
        if not provider.capabilities.lookup:
            return None
        timeout = float(getattr(provider.settings, "literature_timeout_seconds", 20.0))
        return await asyncio.wait_for(provider.get(identifiers), timeout=timeout)

    candidates = [provider for provider in providers.providers if provider.capabilities.lookup]
    results = await asyncio.gather(
        *[call(provider) for provider in candidates], return_exceptions=True
    )
    hits: list[ProviderHit] = []
    errors: list[dict[str, str]] = []
    for provider, result in zip(candidates, results, strict=False):
        if isinstance(result, BaseException):
            errors.append(
                {"provider": provider.name, "error": f"{type(result).__name__}: {result}"}
            )
            continue
        if result is not None:
            hits.append(result)
    return hits, errors


__all__ = [
    "DEFAULT_LIMIT",
    "LiteratureService",
    "MAX_LIMIT",
    "SearchResult",
    "identifiers_from",
]
