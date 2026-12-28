"""Literature intelligence: federated search, deduplication and evidence staging.

The layer is organised as a pipeline, each stage usable on its own:

``query``      one fielded query, rendered per provider
``providers``  official APIs, normalised into :class:`ProviderHit`
``dedup``      identifier/title clustering into :class:`LiteratureWork`
``ranking``    explainable relevance, optional advisory reranking
``fulltext``   open-access JATS parsing with section/paragraph locators
``spans``      evidence-span location and verification against source text
``extraction`` deterministic claim candidates (models may only propose)
``versions``   preprint/peer-review/correction/retraction tracking
``graph``      provenance-aware citation graph
``staging``    candidates into ``candidate_claims`` + evidence spans, never Experiments
``service``    the facade the API, CLI and MCP tools call

Importing this package imports no MCP SDK and performs no network I/O.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "ClaimCandidate",
    "EvidenceSpan",
    "FullTextDocument",
    "LiteratureError",
    "LiteratureService",
    "LiteratureWork",
    "Plan",
    "PlannedQuery",
    "ProviderHit",
    "RankedWork",
    "SearchResult",
    "build_providers",
    "dedupe_hits",
    "plan_query",
    "rank_works",
]

if TYPE_CHECKING:  # pragma: no cover - typing only
    from enzyme_x.literature.records import LiteratureWork, ProviderHit
    from enzyme_x.literature.service import LiteratureService


def __getattr__(name: str) -> Any:
    """Lazy exports so a single module import never pulls the whole pipeline."""
    if name in {"LiteratureWork", "ProviderHit"}:
        from enzyme_x.literature import records

        return getattr(records, name)
    if name in {"PlannedQuery", "plan_query"}:
        from enzyme_x.literature import query

        return getattr(query, name)
    if name in {"dedupe_hits"}:
        from enzyme_x.literature import dedup

        return dedup.dedupe_hits
    if name in {"RankedWork", "rank_works"}:
        from enzyme_x.literature import ranking

        return getattr(ranking, name)
    if name in {"ClaimCandidate"}:
        from enzyme_x.literature import extraction

        return extraction.ClaimCandidate
    if name in {"EvidenceSpan"}:
        from enzyme_x.literature import spans

        return spans.EvidenceSpan
    if name in {"FullTextDocument"}:
        from enzyme_x.literature import fulltext

        return fulltext.FullTextDocument
    if name in {"LiteratureError"}:
        from enzyme_x.literature import errors

        return errors.LiteratureError
    if name in {"LiteratureService", "SearchResult"}:
        from enzyme_x.literature import service

        return getattr(service, name)
    if name == "build_providers":
        from enzyme_x.literature.providers.registry import build_providers

        return build_providers
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
