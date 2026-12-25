"""Lightweight graph analytics (Phase 5 §5) using NetworkX.

Centrality measures *research attention/connectivity in the stored graph*
— never biological importance. Coverage helpers answer representation
questions (which families/clusters/substrates are thin) from the graph +
relational counts.

Performance note (Phase 7 optimisation): ``graph_statistics`` loads the
node/edge rows exactly once and shares them between the NetworkX build
and the quality report (previously two full loads, plus a duplicated
node query). ``research_coverage`` uses SQL aggregates instead of loading
whole tables.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import networkx as nx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from enzyme_x.database.intelligence_models import GraphEdge, GraphNode
from enzyme_x.database.models import EvidenceClaim, Experiment, Protein, Publication
from enzyme_x.knowledge_graph.builder import validate_graph_data


class _NodeRow(NamedTuple):
    id: str
    node_key: str
    entity_type: str
    display_name: str


class _EdgeRow(NamedTuple):
    id: str
    source_node_id: str
    target_node_id: str
    relationship_type: str
    evidence_status: str
    source_database: str | None
    source_record_id: str | None


def _as_int(value: Any) -> int:
    return int(value)


def _load_lightweight(session: Session) -> tuple[list[_NodeRow], list[_EdgeRow]]:
    """Column-pruned load: avoids ORM hydration (and per-row JSON-column
    deserialization) for the read-only statistics/validation paths."""
    nodes = [
        _NodeRow(
            id=r.id, node_key=r.node_key, entity_type=r.entity_type, display_name=r.display_name
        )
        for r in session.execute(
            select(GraphNode.id, GraphNode.node_key, GraphNode.entity_type, GraphNode.display_name)
        )
    ]
    edges = [
        _EdgeRow(
            id=r.id,
            source_node_id=r.source_node_id,
            target_node_id=r.target_node_id,
            relationship_type=r.relationship_type,
            evidence_status=r.evidence_status,
            source_database=r.source_database,
            source_record_id=r.source_record_id,
        )
        for r in session.execute(
            select(
                GraphEdge.id,
                GraphEdge.source_node_id,
                GraphEdge.target_node_id,
                GraphEdge.relationship_type,
                GraphEdge.evidence_status,
                GraphEdge.source_database,
                GraphEdge.source_record_id,
            )
        )
    ]
    return nodes, edges


def _networkx_from(nodes: list[_NodeRow], edges: list[_EdgeRow]) -> nx.Graph:
    graph = nx.Graph()
    key_by_id: dict[str, str] = {}
    for node in nodes:
        graph.add_node(node.node_key, entity_type=node.entity_type, display_name=node.display_name)
        key_by_id[node.id] = node.node_key
    for edge in edges:
        src = key_by_id.get(edge.source_node_id)
        dst = key_by_id.get(edge.target_node_id)
        if src and dst:
            graph.add_edge(
                src,
                dst,
                relationship_type=edge.relationship_type,
                evidence_status=edge.evidence_status,
            )
    return graph


def build_networkx(session: Session) -> nx.Graph:
    nodes, edges = _load_lightweight(session)
    return _networkx_from(nodes, edges)


def graph_statistics(session: Session) -> dict[str, Any]:
    nodes, edges = _load_lightweight(session)
    graph = _networkx_from(nodes, edges)
    degree = dict(graph.degree())
    components = list(nx.connected_components(graph)) if graph.number_of_nodes() else []
    isolated = [n for n, d in degree.items() if d == 0]
    top_attention = sorted(degree.items(), key=lambda kv: kv[1], reverse=True)[:10]
    quality = validate_graph_data(session, nodes, edges)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "components": len(components),
        "largest_component": max((len(c) for c in components), default=0),
        "isolated_nodes": isolated[:100],
        "isolated_count": len(isolated),
        # Research attention only — NOT biological importance.
        "most_connected": [
            {"node_key": k, "degree": v, "interpretation": "research attention in stored graph"}
            for k, v in top_attention
        ],
        "nodes_by_type": quality["nodes_by_type"],
        "edges_by_relationship": quality["edges_by_relationship"],
        "duplicate_edges": quality["duplicate_edges"],
        "invalid_edges": quality["invalid_edges"],
        "graph_version": quality["graph_version"],
        "last_synchronization": quality["last_synchronization"],
    }


def research_coverage(session: Session) -> dict[str, Any]:
    family_label = func.coalesce(func.nullif(Protein.protein_family, ""), "(unclassified)")
    family_rows = session.execute(
        select(
            family_label,
            func.count(func.distinct(Protein.id)),
            func.count(Experiment.id),
        )
        .outerjoin(Experiment, Experiment.protein_id == Protein.id)
        .group_by(family_label)
        .order_by(func.count(func.distinct(Protein.id)).desc())
    ).all()
    families = [
        {"family": str(fam), "proteins": _as_int(pc), "experiments": _as_int(ec)}
        for fam, pc, ec in family_rows
    ]
    has_exp = select(Experiment.id).where(Experiment.protein_id == Protein.id).exists()
    without_rows = session.execute(
        select(Protein.uniprot_accession, Protein.id).where(~has_exp).limit(200)
    ).all()
    substrate_rows = session.execute(
        select(Experiment.substrate_id, func.count())
        .where(Experiment.substrate_id.is_not(None), Experiment.substrate_id != "")
        .group_by(Experiment.substrate_id)
    ).all()
    top_pub_rows = session.execute(
        select(Experiment.publication_id, func.count())
        .where(Experiment.publication_id.is_not(None))
        .group_by(Experiment.publication_id)
        .order_by(func.count().desc())
        .limit(10)
    ).all()
    return {
        "proteins_total": int(session.scalar(select(func.count()).select_from(Protein)) or 0),
        "proteins_with_experiments": int(
            session.scalar(select(func.count()).select_from(Protein).where(has_exp)) or 0
        ),
        "proteins_without_experiments": [acc or pid for acc, pid in without_rows],
        "experiments_total": int(session.scalar(select(func.count()).select_from(Experiment)) or 0),
        "families": families,
        "weakly_represented_families": [f for f in families if f["experiments"] == 0],
        "experiments_by_substrate": {str(k): int(v) for k, v in substrate_rows},
        "publications_by_experiment_count_top": [(pid, int(n)) for pid, n in top_pub_rows],
        "pending_evidence_claims": int(
            session.scalar(
                select(func.count())
                .select_from(EvidenceClaim)
                .where(EvidenceClaim.review_status == "pending")
            )
            or 0
        ),
        "publications_total": int(
            session.scalar(select(func.count()).select_from(Publication)) or 0
        ),
        "note": "Coverage describes stored evidence availability, not biological activity.",
    }
