"""Lightweight graph analytics (Phase 5 §5) using NetworkX.

Centrality measures *research attention/connectivity in the stored graph*
— never biological importance. Coverage helpers answer representation
questions (which families/clusters/substrates are thin) from the graph +
relational counts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
from sqlalchemy.orm import Session

from enzyme_x.database.intelligence_models import GraphEdge, GraphNode
from enzyme_x.database.models import EvidenceClaim, Experiment, Protein, Publication
from enzyme_x.knowledge_graph.builder import validate_graph

try:
    import networkx as _nx  # noqa: F401
except Exception:  # pragma: no cover
    _nx = None  # type: ignore[assignment]


def build_networkx(session: Session) -> nx.Graph:
    graph = nx.Graph()
    for node in session.query(GraphNode).all():
        graph.add_node(node.node_key, entity_type=node.entity_type, display_name=node.display_name)
    key_by_id = {n.id: n.node_key for n in session.query(GraphNode).all()}
    for edge in session.query(GraphEdge).all():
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


def graph_statistics(session: Session) -> dict[str, Any]:
    graph = build_networkx(session)
    degree = dict(graph.degree())
    components = list(nx.connected_components(graph)) if graph.number_of_nodes() else []
    isolated = [n for n, d in degree.items() if d == 0]
    top_attention = sorted(degree.items(), key=lambda kv: kv[1], reverse=True)[:10]
    quality = validate_graph(session)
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
    proteins = session.query(Protein).all()
    experiments = session.query(Experiment).all()
    exp_by_protein: Counter[str] = Counter(e.protein_id for e in experiments)
    family_counts: Counter[str] = Counter()
    family_experiments: Counter[str] = Counter()
    for protein in proteins:
        family = protein.protein_family or "(unclassified)"
        family_counts[family] += 1
        family_experiments[family] += exp_by_protein.get(protein.id, 0)
    substrate_exp: Counter[str] = Counter()
    for exp in experiments:
        if exp.substrate_id:
            substrate_exp[exp.substrate_id] += 1
    pub_exp: Counter[str] = Counter(e.publication_id for e in experiments if e.publication_id)
    weak_families = [
        {"family": fam, "proteins": count, "experiments": family_experiments.get(fam, 0)}
        for fam, count in family_counts.items()
        if family_experiments.get(fam, 0) == 0
    ]
    return {
        "proteins_total": len(proteins),
        "proteins_with_experiments": sum(1 for p in proteins if exp_by_protein.get(p.id)),
        "proteins_without_experiments": [
            p.uniprot_accession or p.id for p in proteins if not exp_by_protein.get(p.id)
        ][:200],
        "experiments_total": len(experiments),
        "families": [
            {"family": fam, "proteins": c, "experiments": family_experiments.get(fam, 0)}
            for fam, c in family_counts.most_common()
        ],
        "weakly_represented_families": weak_families,
        "experiments_by_substrate": dict(substrate_exp),
        "publications_by_experiment_count_top": pub_exp.most_common(10),
        "pending_evidence_claims": session.query(EvidenceClaim)
        .filter(EvidenceClaim.review_status == "pending")
        .count(),
        "publications_total": session.query(Publication).count(),
        "note": "Coverage describes stored evidence availability, not biological activity.",
    }
