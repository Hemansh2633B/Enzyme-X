"""Candidate pool construction (Phase 6 §10).

The pool is drawn only from proteins already stored in Enzyme-X — no
fictional proteins or fabricated candidates. A protein without a target
measurement stays classified as experimentally uncharacterized for that
target regardless of its acquisition score.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment, Organism, Protein
from enzyme_x.database.repositories import ProteinIntelligenceRepository, ResearchRepository
from enzyme_x.prediction.targets.registry import map_endpoint


def kmer_set(sequence: str | None, *, k: int = 3) -> frozenset[str]:
    if not sequence or len(sequence) < k:
        return frozenset()
    return frozenset(sequence[i : i + k] for i in range(len(sequence) - k + 1))


def sequence_distance(a: frozenset[str], b: frozenset[str]) -> float:
    """1 - Jaccard similarity over k-mers (a similarity proxy, not % identity)."""
    if not a or not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return 1.0 - len(a & b) / len(union)


def leader_clusters(
    proteins: list[Protein], *, similarity_threshold: float = 0.7, k: int = 3
) -> dict[str, int]:
    """Greedy leader clustering by k-mer Jaccard similarity (deterministic)."""
    assignment: dict[str, int] = {}
    leaders: list[frozenset[str]] = []
    for protein in sorted(proteins, key=lambda p: p.id):
        kmers = kmer_set(protein.sequence, k=k)
        placed = False
        if kmers:
            for idx, leader in enumerate(leaders):
                if sequence_distance(kmers, leader) <= 1.0 - similarity_threshold:
                    assignment[protein.id] = idx
                    placed = True
                    break
        if not placed:
            assignment[protein.id] = len(leaders)
            leaders.append(kmers)
    return assignment


def build_candidate_pool(
    session: Session,
    *,
    target_key: str | None = None,
    substrate_abbreviation: str | None = None,
    enzyme_family: str | None = None,
    organism_id: str | None = None,
    has_sequence: bool | None = None,
    has_embedding: bool | None = None,
    has_structure: bool | None = None,
    similarity_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Proteins missing (target) experimental characterization, with reasons."""
    intel = ProteinIntelligenceRepository(session)
    research_repo = ResearchRepository(session)
    proteins = session.query(Protein).all()
    experiments = session.query(Experiment).all()
    exp_by_protein: dict[str, list[Experiment]] = {}
    for exp in experiments:
        exp_by_protein.setdefault(exp.protein_id, []).append(exp)

    # Target-mapped coverage per protein (Phase 3 endpoint mapping).
    target_measured: set[str] = set()
    if target_key:
        for exp in experiments:
            if exp.value is None:
                continue
            target, _ = map_endpoint(
                exp.endpoint,
                substrate_abbreviation=substrate_abbreviation,
                material_category=exp.material_category,
            )
            if target is not None and target.id == target_key:
                target_measured.add(exp.protein_id)

    clusters = leader_clusters(proteins, similarity_threshold=similarity_threshold)
    cluster_sizes: Counter[int] = Counter(clusters.values())
    family_counts: Counter[str] = Counter(p.protein_family or "(unclassified)" for p in proteins)

    # Open gap relevance per protein (Phase 4 knowledge gaps).
    gap_refs: dict[str, list[dict[str, Any]]] = {}
    for gap in research_repo.gaps_for(status=None, limit=500):
        if gap.status in {"resolved", "archived"}:
            continue
        for pid in gap.related_protein_ids or []:
            gap_refs.setdefault(str(pid), []).append(
                {
                    "gap_key": gap.gap_key,
                    "category": gap.category,
                    "priority_score": gap.priority_score,
                }
            )

    contradictory_proteins: set[str] = set()
    for claim in research_repo.claims_for(status="contradictory", limit=500):
        if claim.protein_id:
            contradictory_proteins.add(claim.protein_id)

    organisms = {o.id: o for o in session.query(Organism).all()}
    substrate_ids: set[str] | None = None
    if substrate_abbreviation:
        from enzyme_x.database.models import Substrate

        substrate_ids = {
            s.id
            for s in session.query(Substrate).all()
            if (s.abbreviation or "").upper() == substrate_abbreviation.upper()
        }

    pool: list[dict[str, Any]] = []
    for protein in proteins:
        exps = exp_by_protein.get(protein.id, [])
        reasons: list[str] = []
        if not exps:
            reasons.append("no_experiments")
        elif target_key and protein.id not in target_measured:
            reasons.append("no_target_measurement")
        if protein.id in contradictory_proteins:
            reasons.append("conflicting_records")
        if not protein.sequence:
            reasons.append("missing_sequence")
        if not exps and protein.sequence:
            reasons.append("experimentally_uncharacterized")
        numeric_missing_conditions = [
            e.id for e in exps if e.value is not None and e.temperature_c is None and e.ph is None
        ]
        if numeric_missing_conditions:
            reasons.append("incomplete_conditions")

        if target_key and protein.id in target_measured and "conflicting_records" not in reasons:
            continue  # already measured for this target and not conflicting
        if not reasons:
            continue

        embeddings = intel.embeddings_for(protein.id)
        structures = intel.structures_for(protein.id)
        if has_sequence is not None and bool(protein.sequence) != has_sequence:
            continue
        if has_embedding is not None and bool(embeddings) != has_embedding:
            continue
        if has_structure is not None and bool(structures) != has_structure:
            continue
        if enzyme_family and (protein.protein_family or "") != enzyme_family:
            continue
        if organism_id and protein.organism_id != organism_id:
            continue
        if substrate_ids is not None:
            assoc_substrates = {a.substrate_id for a in (protein.associations or [])}
            exp_substrates = {e.substrate_id for e in exps}
            if not (assoc_substrates & substrate_ids or exp_substrates & substrate_ids):
                continue
        if not exps:
            reasons.append("embedding_without_assay" if embeddings else "no_embedding")
        if structures:
            reasons.append("structure_available")

        # §6 candidate context: protein x requested target x polymer
        # class x material info that *already exists* in stored evidence.
        # Missing assay conditions are reported as unknown (None), never
        # invented, and no laboratory protocol is implied anywhere.
        def _substrate_label(obj: Any) -> str | None:
            substrate = getattr(obj, "substrate", None)
            if substrate is None:
                return None
            return substrate.abbreviation or substrate.name

        assoc_substrate_names = sorted(
            {
                label
                for assoc in (protein.associations or [])
                if (label := _substrate_label(assoc)) is not None
            }
        )
        exp_substrate_names = sorted(
            {label for e in exps if (label := _substrate_label(e)) is not None}
        )
        material_context = {
            "polymer_classes": sorted(set(assoc_substrate_names) | set(exp_substrate_names)),
            "material_categories_observed": sorted(
                {e.material_category for e in exps if e.material_category}
            ),
            "conditions_observed": {
                "temperature_c": sorted(
                    {e.temperature_c for e in exps if e.temperature_c is not None}
                ),
                "ph": sorted({e.ph for e in exps if e.ph is not None}),
            },
        }
        pool.append(
            {
                "protein_id": protein.id,
                "accession": protein.uniprot_accession,
                "name": protein.name,
                "family": protein.protein_family,
                "organism_id": protein.organism_id,
                "organism_name": organisms[protein.organism_id].scientific_name
                if protein.organism_id in organisms
                else None,
                "has_sequence": bool(protein.sequence),
                "sequence_length": protein.sequence_length,
                "embedding_models": sorted({e.model_name for e in embeddings}),
                "structure_count": len(structures),
                "experiment_count": len(exps),
                "numeric_count": sum(1 for e in exps if e.value is not None),
                "target_measured": protein.id in target_measured if target_key else False,
                "cluster_id": clusters.get(protein.id),
                "cluster_size": cluster_sizes.get(clusters.get(protein.id, -1), 0),
                "family_size": family_counts.get(protein.protein_family or "(unclassified)", 0),
                "family_experiments": sum(
                    len(exp_by_protein.get(p.id, []))
                    for p in proteins
                    if (p.protein_family or "(unclassified)")
                    == (protein.protein_family or "(unclassified)")
                ),
                "reasons": reasons,
                "candidate_context": {
                    "target_key": target_key,
                    **material_context,
                    "evidence_summary": {
                        "experiments": len(exps),
                        "numeric_measurements": sum(1 for e in exps if e.value is not None),
                        "structures": len(structures),
                        "embeddings": sorted({e.model_name for e in embeddings}),
                        "target_already_measured": (
                            protein.id in target_measured if target_key else False
                        ),
                        "note": (
                            "Computational prioritisation context only; not an "
                            "experimentally validated assay condition."
                        ),
                    },
                },
                "gap_refs": gap_refs.get(protein.id, []),
                "kmers": kmer_set(protein.sequence),
            }
        )
    pool.sort(key=lambda c: c["protein_id"])
    return pool
