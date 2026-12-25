"""Bounded graph queries (Phase 5 §4).

All traversals are depth- and size-bounded; no unrestricted graph query
surface is exposed. Path explanations are assembled only from stored,
provenance-tagged edges — intermediate relationships are never invented.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.intelligence_models import GraphEdge, GraphNode
from enzyme_x.database.repositories import IntelligenceRepository

MAX_DEPTH = 4
MAX_NODES = 500


def _node_out(node: GraphNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "node_key": node.node_key,
        "entity_type": node.entity_type,
        "display_name": node.display_name,
        "external_ids": node.external_ids,
        "metadata": node.metadata_json,
        "source_entity_id": node.source_entity_id,
    }


def _edge_out(session: Session, edge: GraphEdge, key_by_id: dict[str, GraphNode]) -> dict[str, Any]:
    src = key_by_id.get(edge.source_node_id)
    dst = key_by_id.get(edge.target_node_id)
    return {
        "id": edge.id,
        "relationship_type": edge.relationship_type,
        "evidence_status": edge.evidence_status,
        "source_database": edge.source_database,
        "source_record_id": edge.source_record_id,
        "evidence_ref": edge.evidence_ref,
        "confidence": edge.confidence,
        "review_status": edge.review_status,
        "source_node_key": src.node_key if src else edge.source_node_id,
        "target_node_key": dst.node_key if dst else edge.target_node_id,
        "source_entity_type": src.entity_type if src else None,
        "target_entity_type": dst.entity_type if dst else None,
    }


def _key_map(session: Session) -> dict[str, GraphNode]:
    return {n.id: n for n in session.query(GraphNode).all()}


def get_node(session: Session, identifier: str) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    node = repo.get_node(identifier)
    if node is None:
        raise NotFoundError("graph_node", identifier)
    key_by_id = _key_map(session)
    outgoing = repo.edges_for(source_node_id=node.id, limit=200)
    incoming = repo.edges_for(target_node_id=node.id, limit=200)
    return {
        **_node_out(node),
        "outgoing": [_edge_out(session, e, key_by_id) for e in outgoing],
        "incoming": [_edge_out(session, e, key_by_id) for e in incoming],
    }


def search_nodes(
    session: Session,
    *,
    entity_type: str | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    rows = repo.list_nodes(entity_type, search=search, limit=limit, offset=offset)
    return {"items": [_node_out(n) for n in rows], "count": len(rows)}


def neighbors(
    session: Session,
    identifier: str,
    *,
    relationship_type: str | None = None,
    direction: str = "both",
    limit: int = 100,
) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    node = repo.get_node(identifier)
    if node is None:
        raise NotFoundError("graph_node", identifier)
    key_by_id = _key_map(session)
    edges: list[GraphEdge] = []
    if direction in {"out", "both"}:
        edges.extend(
            repo.edges_for(source_node_id=node.id, relationship_type=relationship_type, limit=limit)
        )
    if direction in {"in", "both"}:
        edges.extend(
            repo.edges_for(target_node_id=node.id, relationship_type=relationship_type, limit=limit)
        )
    nodes: dict[str, GraphNode] = {}
    for edge in edges:
        for nid in (edge.source_node_id, edge.target_node_id):
            if nid in key_by_id:
                nodes[nid] = key_by_id[nid]
    return {
        "node": _node_out(node),
        "neighbors": [_node_out(n) for n in nodes.values() if n.id != node.id][:limit],
        "edges": [_edge_out(session, e, key_by_id) for e in edges],
    }


def subgraph(
    session: Session,
    center: str,
    *,
    depth: int = 1,
    entity_types: list[str] | None = None,
    relationship_types: list[str] | None = None,
    limit: int = MAX_NODES,
) -> dict[str, Any]:
    depth = max(0, min(depth, MAX_DEPTH))
    limit = max(1, min(limit, MAX_NODES))
    repo = IntelligenceRepository(session)
    start = repo.get_node(center)
    if start is None:
        raise NotFoundError("graph_node", center)
    key_by_id = _key_map(session)
    seen: dict[str, GraphNode] = {start.id: start}
    collected_edges: list[GraphEdge] = []
    frontier = [start.id]
    for _ in range(depth):
        next_frontier: list[str] = []
        for node_id in frontier:
            edges = list(repo.edges_for(source_node_id=node_id, limit=500)) + list(
                repo.edges_for(target_node_id=node_id, limit=500)
            )
            for edge in edges:
                if relationship_types and edge.relationship_type not in relationship_types:
                    continue
                other_id = (
                    edge.target_node_id if edge.source_node_id == node_id else edge.source_node_id
                )
                other = key_by_id.get(other_id)
                if other is None:
                    continue
                if entity_types and other.entity_type not in entity_types and other_id != start.id:
                    continue
                if other_id not in seen:
                    seen[other_id] = other
                    next_frontier.append(other_id)
                collected_edges.append(edge)
                if len(seen) >= limit:
                    break
            if len(seen) >= limit:
                break
        frontier = next_frontier
        if not frontier or len(seen) >= limit:
            break
    unique_edges: dict[str, GraphEdge] = {}
    for edge in collected_edges:
        unique_edges.setdefault(edge.id, edge)
    return {
        "center": _node_out(start),
        "depth": depth,
        "nodes": [_node_out(n) for n in seen.values()],
        "edges": [_edge_out(session, e, key_by_id) for e in unique_edges.values()],
        "truncated": len(seen) >= limit,
    }


def find_path(
    session: Session,
    source: str,
    target: str,
    *,
    max_depth: int = MAX_DEPTH,
) -> dict[str, Any]:
    """Bounded BFS path with a human-readable explanation (§4.1)."""
    max_depth = max(1, min(max_depth, MAX_DEPTH))
    repo = IntelligenceRepository(session)
    start = repo.get_node(source)
    goal = repo.get_node(target)
    if start is None:
        raise NotFoundError("graph_node", source)
    if goal is None:
        raise NotFoundError("graph_node", target)
    key_by_id = _key_map(session)
    if start.id == goal.id:
        return {
            "found": True,
            "nodes": [_node_out(start)],
            "edges": [],
            "explanation": _node_out(start)["display_name"] or start.node_key,
        }
    queue: deque[tuple[str, list[GraphEdge], list[GraphNode]]] = deque()
    queue.append((start.id, [], [start]))
    visited = {start.id}
    expansions = 0
    while queue and expansions < MAX_NODES:
        node_id, path_edges, path_nodes = queue.popleft()
        if len(path_edges) >= max_depth:
            continue
        expansions += 1
        edges = list(repo.edges_for(source_node_id=node_id, limit=500)) + list(
            repo.edges_for(target_node_id=node_id, limit=500)
        )
        for edge in edges:
            other_id = (
                edge.target_node_id if edge.source_node_id == node_id else edge.source_node_id
            )
            if other_id in visited:
                continue
            other = key_by_id.get(other_id)
            if other is None:
                continue
            new_edges = [*path_edges, edge]
            new_nodes = [*path_nodes, other]
            if other_id == goal.id:
                explanation = _explain(new_nodes, new_edges)
                return {
                    "found": True,
                    "nodes": [_node_out(n) for n in new_nodes],
                    "edges": [_edge_out(session, e, key_by_id) for e in new_edges],
                    "explanation": explanation,
                }
            visited.add(other_id)
            queue.append((other_id, new_edges, new_nodes))
    return {"found": False, "nodes": [], "edges": [], "explanation": ""}


def _explain(nodes: list[GraphNode], edges: list[GraphEdge]) -> str:
    parts: list[str] = []
    key_by_id = {n.id: n for n in nodes}
    current = nodes[0]
    parts.append(current.display_name or current.node_key)
    for edge in edges:
        nxt = key_by_id.get(edge.target_node_id) or key_by_id.get(edge.source_node_id)
        if nxt is None or nxt.id == current.id:
            # Edge traversed backwards; pick the other endpoint.
            other_id = edge.source_node_id
            nxt = key_by_id.get(other_id, nxt)
        ref = edge.source_record_id or edge.source_database
        parts.append(
            f" --[{edge.relationship_type} ({edge.evidence_status}, via {ref})]--> "
            f"{(nxt.display_name if nxt else '?') or '?'}"
        )
        if nxt is not None:
            current = nxt
    return "".join(parts)


def list_edges(
    session: Session,
    *,
    relationship_type: str | None = None,
    source_node: str | None = None,
    target_node: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    stmt = select(GraphEdge).order_by(GraphEdge.relationship_type)
    if relationship_type:
        stmt = stmt.where(GraphEdge.relationship_type == relationship_type)
    if source_node:
        node = repo.get_node(source_node)
        if node is None:
            raise NotFoundError("graph_node", source_node)
        stmt = stmt.where(GraphEdge.source_node_id == node.id)
    if target_node:
        node = repo.get_node(target_node)
        if node is None:
            raise NotFoundError("graph_node", target_node)
        stmt = stmt.where(GraphEdge.target_node_id == node.id)
    rows = list(session.scalars(stmt.limit(limit).offset(offset)))
    key_by_id = _key_map(session)
    return {"items": [_edge_out(session, e, key_by_id) for e in rows], "count": len(rows)}


def nodes_by_external_id(session: Session, external_id_value: str) -> list[dict[str, Any]]:
    """Lookup nodes whose external ids contain the value (bounded)."""
    rows = session.query(GraphNode).all()
    out: list[dict[str, Any]] = []
    needle = external_id_value.lower()
    for node in rows:
        haystacks = [str(v).lower() for v in (node.external_ids or {}).values()]
        flat: list[str] = []
        for item in haystacks:
            flat.append(item)
        if any(needle == h or needle in h for h in flat) or node.node_key.lower() == needle:
            out.append(_node_out(node))
        if len(out) >= 100:
            break
    return out
