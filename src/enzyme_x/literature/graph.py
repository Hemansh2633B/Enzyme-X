"""Provenance-aware citation graph.

Every edge records *who said so*: the provider, the direction (the seed cites
the neighbour, or the neighbour cites the seed) and when it was retrieved. An edge
is therefore auditable — a citation count that later changed is explainable rather
than mysterious.

The graph is bounded twice (`depth`, `max_nodes`) because citation neighbourhoods
are effectively infinite and an agent call must stay within its timeout budget.
Truncation is reported, not hidden.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import Field

from enzyme_x.literature.providers.registry import ProviderSet
from enzyme_x.literature.records import (
    LiteratureModel,
    LiteratureWork,
    ProviderHit,
    WorkIdentifiers,
)

RELATION_CITES = "cites"
RELATION_CITED_BY = "cited_by"


class GraphNode(LiteratureModel):
    node_id: str
    kind: str = "identifier"
    title: str | None = None
    year: int | None = None
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    openalex_id: str | None = None
    depth: int = 0
    is_seed: bool = False
    providers: list[str] = Field(default_factory=list)


class GraphEdge(LiteratureModel):
    source: str
    target: str
    relation: str
    provider: str
    retrieved_at: str
    evidence: str | None = None
    """Which endpoint answered (``references``/``citations``)."""


class CitationGraph(LiteratureModel):
    seeds: list[str] = Field(default_factory=list)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    depth: int = 1
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)
    provider_errors: list[dict[str, str]] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds": list(self.seeds),
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": [node.model_dump(mode="json") for node in self.nodes],
            "edges": [edge.model_dump(mode="json") for edge in self.edges],
            "depth": self.depth,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "provider_errors": list(self.provider_errors),
            "relations": {
                RELATION_CITES: sum(1 for edge in self.edges if edge.relation == RELATION_CITES),
                RELATION_CITED_BY: sum(
                    1 for edge in self.edges if edge.relation == RELATION_CITED_BY
                ),
            },
        }


def node_id_for(identifiers: WorkIdentifiers) -> str:
    keys = identifiers.identity_keys()
    if keys:
        return keys[0]
    return "identifier:unknown"


def _node_from_identifiers(identifiers: WorkIdentifiers, *, depth: int, provider: str) -> GraphNode:
    return GraphNode(
        node_id=node_id_for(identifiers),
        doi=identifiers.doi,
        pmid=identifiers.pmid,
        pmcid=identifiers.pmcid,
        openalex_id=identifiers.openalex_id,
        depth=depth,
        providers=[provider],
    )


def _as_source(work: LiteratureWork) -> ProviderHit | WorkIdentifiers:
    """Give a provider the richest record we hold for the work."""
    return work.hits[0] if work.hits else work.identifiers


def _work_node(work: LiteratureWork, *, depth: int, is_seed: bool = False) -> GraphNode:
    return GraphNode(
        node_id=work.work_id,
        kind="work",
        title=work.title,
        year=work.year,
        doi=work.identifiers.doi,
        pmid=work.identifiers.pmid,
        pmcid=work.identifiers.pmcid,
        openalex_id=work.identifiers.openalex_id,
        depth=depth,
        is_seed=is_seed,
        providers=work.providers,
    )


async def build_citation_graph(
    seeds: list[LiteratureWork],
    providers: ProviderSet,
    *,
    depth: int = 1,
    max_nodes: int = 50,
    include_references: bool = True,
    include_citations: bool = True,
) -> CitationGraph:
    """Expand the citation neighbourhood of ``seeds`` through capable providers."""
    graph = CitationGraph(seeds=[work.work_id for work in seeds], depth=depth)
    nodes: dict[str, GraphNode] = {
        work.work_id: _work_node(work, depth=0, is_seed=True) for work in seeds
    }
    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()
    frontier: list[LiteratureWork] = list(seeds)
    warnings: list[str] = []

    for current_depth in range(1, max(0, depth) + 1):
        if not frontier:
            break
        next_frontier: list[LiteratureWork] = []
        for work in frontier:
            for provider in providers.providers:
                capabilities = provider.capabilities
                if include_references and capabilities.references:
                    try:
                        references = await provider.references(_as_source(work))
                    except Exception as exc:  # noqa: BLE001 - one provider must not break the graph
                        graph.provider_errors.append(
                            {
                                "provider": provider.name,
                                "operation": "references",
                                "error": str(exc),
                            }
                        )
                        references = []
                    for identifiers in references:
                        if len(nodes) >= max_nodes:
                            graph.truncated = True
                            break
                        target = node_id_for(identifiers)
                        node = nodes.get(target) or _node_from_identifiers(
                            identifiers, depth=current_depth, provider=provider.name
                        )
                        nodes.setdefault(target, node)
                        _add_edge(
                            edges,
                            seen_edges,
                            GraphEdge(
                                source=work.work_id,
                                target=target,
                                relation=RELATION_CITES,
                                provider=provider.name,
                                retrieved_at=datetime.now(UTC).isoformat(),
                                evidence="references",
                            ),
                        )
                if include_citations and capabilities.citations:
                    try:
                        citations = await provider.citations(_as_source(work))
                    except Exception as exc:  # noqa: BLE001
                        graph.provider_errors.append(
                            {"provider": provider.name, "operation": "citations", "error": str(exc)}
                        )
                        citations = []
                    for identifiers in citations:
                        if len(nodes) >= max_nodes:
                            graph.truncated = True
                            break
                        source = node_id_for(identifiers)
                        node = nodes.get(source) or _node_from_identifiers(
                            identifiers, depth=current_depth, provider=provider.name
                        )
                        nodes.setdefault(source, node)
                        _add_edge(
                            edges,
                            seen_edges,
                            GraphEdge(
                                source=source,
                                target=work.work_id,
                                relation=RELATION_CITED_BY,
                                provider=provider.name,
                                retrieved_at=datetime.now(UTC).isoformat(),
                                evidence="citations",
                            ),
                        )
            if graph.truncated:
                break
        if graph.truncated:
            break
        frontier = next_frontier

    if graph.truncated:
        warnings.append(
            f"citation graph truncated at {max_nodes} nodes; cite it as a bounded neighbourhood"
        )
    if not any(provider.capabilities.citations for provider in providers.providers):
        warnings.append("no enabled provider exposes a cited-by endpoint")
    if not any(provider.capabilities.references for provider in providers.providers):
        warnings.append("no enabled provider exposes a reference list")
    graph.nodes = list(nodes.values())
    graph.edges = edges
    graph.warnings = warnings
    return graph


def _add_edge(edges: list[GraphEdge], seen: set[tuple[str, str, str]], edge: GraphEdge) -> None:
    key = (edge.source, edge.target, edge.relation)
    if key in seen:
        return
    seen.add(key)
    edges.append(edge)


__all__ = [
    "CitationGraph",
    "GraphEdge",
    "GraphNode",
    "RELATION_CITED_BY",
    "RELATION_CITES",
    "build_citation_graph",
    "node_id_for",
]
