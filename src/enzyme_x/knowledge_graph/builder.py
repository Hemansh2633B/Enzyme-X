"""Graph projection builder + incremental synchronisation (Phase 5 §3).

The relational database stays authoritative. `compute_projection` derives
the desired node/edge set from Phase 1-4 tables (typed, provenance-tagged);
`sync_graph` diffs it against the stored projection so unchanged records
are untouched — a full rebuild is never required after one publication is
added. Invalid relationships are skipped and reported, never silently
stored; sync errors are recorded on the synchronization row.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import GraphEvidenceStatus, GraphSyncStatus
from enzyme_x.database.intelligence_models import (
    GraphEdge,
    GraphNode,
    GraphSynchronization,
)
from enzyme_x.database.models import (
    DataSource,
    EvidenceClaim,
    Experiment,
    Organism,
    Protein,
    Publication,
    Substrate,
)
from enzyme_x.database.repositories import ProteinIntelligenceRepository
from enzyme_x.knowledge_graph.types import ENTITY_TYPES, validate_relationship


def node_key(entity_type: str, source_entity_id: str) -> str:
    return f"{entity_type}:{source_entity_id}"


def _assay_key(publication_id: str | None, protein_id: str, substrate_id: str | None) -> str:
    raw = f"{publication_id or ''}|{protein_id}|{substrate_id or ''}"
    return node_key("experimental_assay", str(uuid.uuid5(uuid.NAMESPACE_URL, raw)))


def _slug(value: str) -> str:
    return "-".join(value.strip().lower().split())[:80]


def _condition_key(exp: Experiment) -> str | None:
    parts = [
        exp.temperature_c,
        exp.ph,
        exp.duration_value,
        exp.duration_unit,
        exp.enzyme_concentration_value,
        exp.enzyme_concentration_unit,
    ]
    if all(p is None for p in parts):
        return None
    digest = hashlib.sha256(repr(parts).encode()).hexdigest()[:32]
    return node_key("experimental_condition", digest)


class _Projection:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str, str | None], dict[str, Any]] = {}
        self.errors: list[str] = []

    def node(
        self,
        entity_type: str,
        source_id: str,
        *,
        display_name: str | None = None,
        external_ids: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> str:
        if entity_type not in ENTITY_TYPES:
            self.errors.append(f"unknown entity type {entity_type!r}")
            return key or node_key(entity_type, source_id)
        k = key or node_key(entity_type, source_id)
        self.nodes[k] = {
            "node_key": k,
            "entity_type": entity_type,
            "source_entity_type": entity_type,
            "source_entity_id": source_id,
            "display_name": display_name,
            "external_ids": external_ids or {},
            "metadata_json": metadata or {},
        }
        return k

    def edge(
        self,
        source_key: str,
        target_key: str,
        relationship_type: str,
        *,
        source_database: str = "enzyme_x",
        source_record_id: str | None = None,
        evidence_ref: dict[str, Any] | None = None,
        confidence: float | None = None,
        review_status: str = "recorded",
    ) -> None:
        source_type = source_key.split(":", 1)[0]
        target_type = target_key.split(":", 1)[0]
        try:
            status = validate_relationship(relationship_type, source_type, target_type)
        except ValueError as exc:
            self.errors.append(str(exc))
            return
        identity = (source_key, target_key, relationship_type, source_record_id)
        self.edges[identity] = {
            "source_key": source_key,
            "target_key": target_key,
            "relationship_type": relationship_type,
            "evidence_status": status.value,
            "source_database": source_database,
            "source_record_id": source_record_id,
            "evidence_ref": evidence_ref or {},
            "confidence": confidence,
            "review_status": review_status,
        }


def compute_projection(session: Session) -> _Projection:
    proj = _Projection()
    intel = ProteinIntelligenceRepository(session)

    substrates = {s.id: s for s in session.query(Substrate).all()}
    publications = {p.id: p for p in session.query(Publication).all()}
    organisms = {o.id: o for o in session.query(Organism).all()}
    for source in session.query(DataSource).all():
        proj.node("data_source", source.id, display_name=source.name)

    def source_key_for(name: str | None) -> str | None:
        if not name:
            return None
        for src in session.query(DataSource).all():
            if src.name and src.name.lower() == name.lower():
                return node_key("data_source", src.id)
        return None

    # Substrates + material classification.
    for substrate in substrates.values():
        key = proj.node(
            "substrate",
            substrate.id,
            display_name=substrate.name,
            external_ids={"abbreviation": substrate.abbreviation},
            metadata={"material_category": substrate.material_category},
        )
        category = (substrate.material_category or "").lower()
        if category in {"polymer", "oligomer"}:
            mat_key = proj.node(category, _slug(category), display_name=category.capitalize())
            proj.edge(key, mat_key, "CLASSIFIED_AS_MATERIAL", source_record_id=substrate.id)

    # Organisms + taxa.
    for organism in organisms.values():
        key = proj.node(
            "organism",
            organism.id,
            display_name=organism.scientific_name or organism.common_name or organism.id,
            external_ids={
                "ncbi_taxonomy_id": organism.ncbi_taxonomy_id,
                "source_id": organism.source_id,
            },
            metadata={"source": organism.source},
        )
        if organism.ncbi_taxonomy_id:
            taxon_key = proj.node(
                "taxon",
                str(organism.ncbi_taxonomy_id),
                display_name=organism.scientific_name or str(organism.ncbi_taxonomy_id),
            )
            proj.edge(key, taxon_key, "BELONGS_TO_TAXON", source_record_id=organism.id)

    # Publications.
    for pub in publications.values():
        proj.node(
            "publication",
            pub.id,
            display_name=(pub.title or pub.id)[:200],
            external_ids={
                "doi": pub.doi,
                "pmid": pub.pmid,
                "pmcid": pub.pmcid,
                "source_id": pub.source_id,
            },
            metadata={"year": pub.publication_year, "source": pub.source, "journal": pub.journal},
        )

    proteins = session.query(Protein).all()
    experiments = session.query(Experiment).all()
    experiments_by_protein: dict[str, list[Experiment]] = {}
    for exp in experiments:
        experiments_by_protein.setdefault(exp.protein_id, []).append(exp)

    for protein in proteins:
        pkey = proj.node(
            "protein",
            protein.id,
            display_name=protein.name or protein.uniprot_accession or protein.id,
            external_ids={
                "uniprot_accession": protein.uniprot_accession,
                "source_id": protein.source_id,
                "accessions": protein.accessions or [],
            },
            metadata={
                "source": protein.source,
                "protein_family": protein.protein_family,
                "has_sequence": bool(protein.sequence),
                "verified": bool(protein.verified),
            },
        )
        if protein.organism_id and protein.organism_id in organisms:
            proj.edge(
                pkey,
                node_key("organism", protein.organism_id),
                "BELONGS_TO_ORGANISM",
                source_record_id=protein.id,
            )
        if protein.protein_family:
            fam_key = proj.node(
                "enzyme_family",
                _slug(protein.protein_family),
                display_name=protein.protein_family,
            )
            proj.edge(pkey, fam_key, "CLASSIFIED_AS_FAMILY", source_record_id=protein.id)
        if protein.sequence:
            seq_key = proj.node(
                "protein_sequence",
                protein.id,
                display_name=f"Sequence of {protein.uniprot_accession or protein.id}",
                metadata={
                    "length": protein.sequence_length,
                    "sequence_sha256": protein.sequence_md5,
                },
            )
            proj.edge(pkey, seq_key, "HAS_SEQUENCE", source_record_id=protein.id)
        for assoc in protein.associations or []:
            if assoc.substrate_id not in substrates:
                continue
            status = (
                GraphEvidenceStatus.EXPERIMENTAL
                if assoc.verified
                else GraphEvidenceStatus.LITERATURE
            )
            # Association edges carry their own provenance; override status by
            # storing under the registry default only when experimental.
            ekey_before = len(proj.edges)
            proj.edge(
                pkey,
                node_key("substrate", assoc.substrate_id),
                "ASSOCIATED_WITH_SUBSTRATE",
                source_database=str(assoc.source or "enzyme_x"),
                source_record_id=assoc.id,
                evidence_ref={
                    "oligomer_only": assoc.oligomer_only,
                    "verified": bool(assoc.verified),
                    "evidence_type": str(assoc.evidence_type),
                },
                review_status="verified" if assoc.verified else "recorded",
            )
            if (
                len(proj.edges) > ekey_before
                and status.value != GraphEvidenceStatus.EXPERIMENTAL.value
            ):
                last = proj.edges[
                    (
                        pkey,
                        node_key("substrate", assoc.substrate_id),
                        "ASSOCIATED_WITH_SUBSTRATE",
                        assoc.id,
                    )
                ]
                last["evidence_status"] = status.value
        for pub_id in _protein_publication_ids(protein):
            if pub_id in publications:
                proj.edge(
                    pkey,
                    node_key("publication", pub_id),
                    "DESCRIBED_IN",
                    source_record_id=protein.id,
                )
        # Phase 2 computational entities.
        try:
            for fs in intel.feature_sets_for(protein.id):
                fk = proj.node(
                    "protein_feature_set",
                    fs.id,
                    display_name=f"Features ({fs.category})",
                    metadata={"category": fs.category, "schema": fs.feature_schema_version},
                    external_ids={"sequence_sha256": fs.sequence_sha256},
                )
                proj.edge(pkey, fk, "HAS_FEATURE_SET", source_record_id=fs.id)
            for emb in intel.embeddings_for(protein.id):
                ek = proj.node(
                    "protein_embedding",
                    emb.id,
                    display_name=f"Embedding {emb.model_name}",
                    metadata={"model": emb.model_name, "dimension": emb.dimension},
                    external_ids={"sequence_sha256": emb.sequence_sha256},
                )
                proj.edge(pkey, ek, "HAS_EMBEDDING", source_record_id=emb.id)
            for structure in intel.structures_for(protein.id):
                sk = proj.node(
                    "protein_structure",
                    structure.id,
                    display_name=structure.external_id,
                    external_ids={"external_id": structure.external_id, "source": structure.source},
                    metadata={
                        "classification": structure.classification,
                        "method": structure.experimental_method,
                        "resolution": structure.resolution,
                    },
                )
                proj.edge(pkey, sk, "HAS_STRUCTURE", source_record_id=structure.id)
                try:
                    analyses = intel.structure_analyses_for(structure.id)
                except Exception:  # noqa: BLE001
                    analyses = []
                for analysis in analyses or []:
                    ak = proj.node(
                        "structural_analysis",
                        analysis.id,
                        display_name=f"Analysis {analysis.id[:8]}",
                        metadata={"version": getattr(analysis, "analysis_version", None)},
                    )
                    proj.edge(sk, ak, "HAS_STRUCTURAL_ANALYSIS", source_record_id=analysis.id)
        except Exception as exc:  # noqa: BLE001 - Phase 2 tables optional in slim DBs
            proj.errors.append(f"protein {protein.id} phase2 context: {exc}")

    # Experiments -> assays, measurements, conditions, products.
    for exp in experiments:
        mkey = proj.node(
            "experimental_measurement",
            exp.id,
            display_name=f"{exp.endpoint} = {exp.value} {exp.unit or ''}".strip(),
            external_ids={"source_record_id": exp.source_record_id},
            metadata={
                "endpoint": exp.endpoint,
                "value": exp.value,
                "unit": exp.unit,
                "material_category": exp.material_category,
                "evidence_type": exp.evidence_type,
                "source": exp.source,
            },
        )
        pkey = node_key("protein", exp.protein_id)
        if exp.protein_id in {p.id for p in proteins}:
            proj.edge(
                mkey,
                pkey,
                "MEASURED_ON",
                source_database=str(exp.source or "enzyme_x"),
                source_record_id=exp.id,
                review_status="recorded",
            )
        assay_key = _assay_key(exp.publication_id, exp.protein_id, exp.substrate_id)
        proj.node(
            "experimental_assay",
            assay_key.split(":", 1)[1],
            display_name="Assay",
            metadata={
                "publication_id": exp.publication_id,
                "protein_id": exp.protein_id,
                "substrate_id": exp.substrate_id,
            },
            key=assay_key,
        )
        proj.edge(pkey, assay_key, "INVESTIGATED_IN", source_record_id=exp.id)
        proj.edge(assay_key, mkey, "MEASURES", source_record_id=exp.id)
        if exp.publication_id and exp.publication_id in publications:
            proj.edge(
                pkey,
                node_key("publication", exp.publication_id),
                "DESCRIBED_IN",
                source_database=str(exp.source or "enzyme_x"),
                source_record_id=exp.id,
            )
            proj.edge(
                mkey,
                node_key("publication", exp.publication_id),
                "REPORTS_IN",
                source_record_id=exp.id,
            )
            proj.edge(
                assay_key,
                node_key("publication", exp.publication_id),
                "REPORTS_IN",
                source_record_id=exp.id,
            )
            proj.edge(
                node_key("publication", exp.publication_id),
                mkey,
                "SUPPORTS",
                source_record_id=exp.id,
            )
        if exp.substrate_id and exp.substrate_id in substrates:
            proj.edge(
                assay_key,
                node_key("substrate", exp.substrate_id),
                "USES_SUBSTRATE",
                source_record_id=exp.id,
            )
            proj.edge(
                mkey,
                node_key("substrate", exp.substrate_id),
                "USES_SUBSTRATE",
                source_record_id=exp.id,
            )
        cond_key = _condition_key(exp)
        if cond_key:
            proj.node(
                "experimental_condition",
                cond_key.split(":", 1)[1],
                display_name="Assay conditions",
                metadata={
                    "temperature_c": exp.temperature_c,
                    "ph": exp.ph,
                    "duration_value": exp.duration_value,
                    "duration_unit": exp.duration_unit,
                    "enzyme_concentration_value": exp.enzyme_concentration_value,
                },
                key=cond_key,
            )
            proj.edge(mkey, cond_key, "HAS_CONDITION", source_record_id=exp.id)
        for product in exp.degradation_products or []:
            prod_key = proj.node(
                "degradation_product", _slug(str(product)), display_name=str(product)
            )
            proj.edge(mkey, prod_key, "PRODUCES", source_record_id=exp.id)
        skey = source_key_for(exp.source)
        if skey:
            proj.edge(mkey, skey, "FROM_SOURCE", source_record_id=exp.id)

    _add_claims(session, proj, experiments)
    _add_prediction_nodes(session, proj, proteins)
    _add_research_nodes(session, proj)
    return proj


def _protein_publication_ids(protein: Protein) -> list[str]:
    ids: list[str] = []
    try:
        ids = [p.id for p in (protein.publications or [])]
    except Exception:  # noqa: BLE001
        ids = []
    return ids


def _add_claims(session: Session, proj: _Projection, experiments: list[Experiment]) -> None:
    exp_ids = {e.id for e in experiments}
    for claim in session.query(EvidenceClaim).all():
        key = proj.node(
            "scientific_claim",
            claim.id,
            display_name=(claim.claim_type or "claim"),
            metadata={
                "evidence_type": claim.evidence_type,
                "review_status": claim.review_status,
                "claim_type": claim.claim_type,
            },
            external_ids={"claim_id": claim.claim_id, "source_record_id": claim.source_record_id},
        )
        if claim.publication_id:
            proj.edge(
                node_key("publication", claim.publication_id),
                key,
                "SUPPORTS",
                source_record_id=claim.id,
                confidence=claim.confidence,
            )
        if claim.protein_id:
            proj.edges.setdefault(
                (key, node_key("protein", claim.protein_id), "CONCERNS_PROTEIN", claim.id),
                {
                    "source_key": key,
                    "target_key": node_key("protein", claim.protein_id),
                    "relationship_type": "CONCERNS_PROTEIN",
                    "evidence_status": "literature",
                    "source_database": str(claim.source_database or "enzyme_x"),
                    "source_record_id": claim.id,
                    "evidence_ref": {},
                    "confidence": claim.confidence,
                    "review_status": str(claim.review_status or "pending"),
                },
            )

    from enzyme_x.database.research_models import CandidateClaim

    for cand in session.query(CandidateClaim).all():
        key = proj.node(
            "candidate_claim",
            cand.id,
            display_name=(cand.claim_type or "candidate claim"),
            metadata={
                "status": cand.status,
                "review_status": cand.review_status,
                "endpoint": cand.endpoint,
                "value": cand.value,
                "unit": cand.unit,
                "evidence_category": cand.evidence_category,
                "staged": True,
            },
        )
        if cand.publication_id:
            proj.edge(
                key,
                node_key("publication", cand.publication_id),
                "STAGED_FROM",
                source_record_id=cand.id,
            )
            proj.edge(
                node_key("publication", cand.publication_id),
                key,
                "SUPPORTS",
                source_record_id=cand.id,
            )
        if cand.protein_id:
            proj.edges.setdefault(
                (key, node_key("protein", cand.protein_id), "CONCERNS_PROTEIN", cand.id),
                {
                    "source_key": key,
                    "target_key": node_key("protein", cand.protein_id),
                    "relationship_type": "CONCERNS_PROTEIN",
                    "evidence_status": "hypothesis",
                    "source_database": "autonomous_research",
                    "source_record_id": cand.id,
                    "evidence_ref": {"status": cand.status},
                    "confidence": cand.confidence,
                    "review_status": str(cand.review_status or "pending"),
                },
            )
        if cand.applied_experiment_id and cand.applied_experiment_id in exp_ids:
            proj.edge(
                key,
                node_key("experimental_measurement", cand.applied_experiment_id),
                "APPLIED_AS",
                source_record_id=cand.id,
            )
        verification = cand.verification or {}
        for contra in verification.get("contradictions") or []:
            target_key = None
            if contra.get("source") == "experiment" and contra.get("id") in exp_ids:
                target_key = node_key("experimental_measurement", contra["id"])
            elif contra.get("source") == "candidate_claim" and contra.get("id"):
                target_key = node_key("candidate_claim", str(contra["id"]))
            if target_key:
                proj.edge(
                    key, target_key, "CONTRADICTS", source_record_id=cand.id, evidence_ref=contra
                )


def _add_prediction_nodes(session: Session, proj: _Projection, proteins: list[Protein]) -> None:
    from enzyme_x.database.prediction_models import (
        DatasetObservation,
        PredictionDataset,
        PredictionLog,
        RegisteredModel,
        TrainingRun,
    )

    protein_ids = {p.id for p in proteins}
    datasets = {d.id: d for d in session.query(PredictionDataset).all()}
    for dataset in datasets.values():
        proj.node(
            "training_dataset",
            dataset.id,
            display_name=f"{dataset.target_key} dataset v{dataset.version}",
            metadata={
                "target_key": dataset.target_key,
                "version": dataset.version,
                "status": dataset.status,
                "observations": dataset.observation_count,
                "proteins": dataset.protein_count,
                "is_synthetic": bool(dataset.is_synthetic),
            },
        )
        proj.node(
            "dataset_version",
            dataset.id,
            display_name=f"{dataset.target_key} v{dataset.version}",
            metadata={"target_key": dataset.target_key, "status": dataset.status},
        )
    for obs in session.query(DatasetObservation).all():
        if obs.experiment_id:
            proj.edge(
                node_key("training_dataset", obs.dataset_id),
                node_key("experimental_measurement", obs.experiment_id),
                "DERIVED_FROM",
                source_record_id=obs.id,
            )
    models = {m.id: m for m in session.query(RegisteredModel).all()}
    for model in models.values():
        key = proj.node(
            "regression_model",
            model.id,
            display_name=model.model_key,
            metadata={
                "target_key": model.target_key,
                "status": model.status,
                "version": model.version,
            },
        )
        run_row = session.get(TrainingRun, model.run_id)
        dataset_id = run_row.dataset_id if run_row is not None else None
        if dataset_id and dataset_id in datasets:
            proj.edge(
                key,
                node_key("training_dataset", dataset_id),
                "TRAINED_ON",
                source_record_id=model.id,
            )
            proj.edge(
                key,
                node_key("dataset_version", dataset_id),
                "USES_DATASET",
                source_record_id=model.id,
            )
    for log in session.query(PredictionLog).all():
        key = proj.node(
            "prediction",
            log.id,
            display_name=f"Prediction ({log.target_key})",
            metadata={
                "target_key": log.target_key,
                "value": log.prediction,
                "interval": [log.interval_lower, log.interval_upper],
                "domain_status": log.domain_status,
                "computational": True,
            },
        )
        if log.model_id and log.model_id in models:
            proj.edge(
                key,
                node_key("regression_model", log.model_id),
                "GENERATED_BY",
                source_record_id=log.id,
            )
            run_row = session.get(TrainingRun, models[log.model_id].run_id)
            dataset_id = run_row.dataset_id if run_row is not None else None
            if dataset_id and dataset_id in datasets:
                proj.edge(
                    key,
                    node_key("training_dataset", dataset_id),
                    "USES_DATASET",
                    source_record_id=log.id,
                )
        if log.protein_id and log.protein_id in protein_ids:
            proj.edge(
                key,
                node_key("protein", log.protein_id),
                "CONCERNS_PROTEIN",
                source_record_id=log.id,
            )
            proj.edge(
                node_key("protein", log.protein_id), key, "HAS_PREDICTION", source_record_id=log.id
            )


def _add_research_nodes(session: Session, proj: _Projection) -> None:
    from enzyme_x.database.research_models import (
        KnowledgeGap,
        ResearchHypothesis,
        ResearchIteration,
        ResearchQuestion,
        ResearchSession,
    )

    sessions = {s.id: s for s in session.query(ResearchSession).all()}
    for row in sessions.values():
        proj.node(
            "research_session",
            row.id,
            display_name=(row.objective or row.id)[:200],
            metadata={"status": row.status, "iterations": row.current_iteration},
        )
    iterations = {i.id: i for i in session.query(ResearchIteration).all()}
    for it in iterations.values():
        key = proj.node(
            "research_iteration",
            it.id,
            display_name=f"Iteration {it.number}",
            metadata={"result": it.result, "state": it.state, "session_id": it.session_id},
        )
        if it.session_id in sessions:
            proj.edge(
                key,
                node_key("research_session", it.session_id),
                "BELONGS_TO_SESSION",
                source_record_id=it.id,
            )
    questions = session.query(ResearchQuestion).all()
    gaps = {g.id: g for g in session.query(KnowledgeGap).all()}
    for question in questions:
        key = proj.node(
            "research_question",
            question.id,
            display_name=(question.question or "")[:200],
            metadata={"status": question.status, "priority": question.priority},
        )
        if question.gap_id and question.gap_id in gaps:
            proj.edge(
                node_key("knowledge_gap", question.gap_id),
                key,
                "AFFECTS_QUESTION",
                source_record_id=question.id,
            )
        target = question.iteration_id or None
        if target and target in iterations:
            proj.edge(
                key,
                node_key("research_iteration", target),
                "PLANNED_IN",
                source_record_id=question.id,
            )
        elif question.session_id in sessions:
            proj.edge(
                key,
                node_key("research_session", question.session_id),
                "PLANNED_IN",
                source_record_id=question.id,
            )
    for gap in gaps.values():
        key = proj.node(
            "knowledge_gap",
            gap.id,
            display_name=gap.title,
            metadata={
                "category": gap.category,
                "status": gap.status,
                "priority_score": gap.priority_score,
                "gap_key": gap.gap_key,
            },
        )
        if gap.session_id in sessions:
            proj.edge(
                key,
                node_key("research_session", gap.session_id),
                "BELONGS_TO_SESSION",
                source_record_id=gap.id,
            )
        for pid in gap.related_protein_ids or []:
            proj.edges.setdefault(
                (key, node_key("protein", str(pid)), "CONCERNS_PROTEIN", gap.id),
                {
                    "source_key": key,
                    "target_key": node_key("protein", str(pid)),
                    "relationship_type": "CONCERNS_PROTEIN",
                    "evidence_status": "direct",
                    "source_database": "autonomous_research",
                    "source_record_id": gap.id,
                    "evidence_ref": {"gap_key": gap.gap_key},
                    "confidence": None,
                    "review_status": "recorded",
                },
            )
        if gap.session_id and gap.last_seen_iteration:
            for it in iterations.values():
                if it.session_id == gap.session_id and it.number == gap.last_seen_iteration:
                    proj.edge(
                        key,
                        node_key("research_iteration", it.id),
                        "ADDRESSED_BY",
                        source_record_id=gap.id,
                    )
    for hyp in session.query(ResearchHypothesis).all():
        key = proj.node(
            "research_hypothesis",
            hyp.id,
            display_name=(hyp.statement or "")[:200],
            metadata={"status": hyp.status, "confidence": hyp.confidence},
        )
        if hyp.session_id in sessions:
            proj.edge(
                key,
                node_key("research_session", hyp.session_id),
                "BELONGS_TO_SESSION",
                source_record_id=hyp.id,
            )
        for pid in hyp.protein_ids or []:
            proj.edges.setdefault(
                (key, node_key("protein", str(pid)), "CONCERNS_PROTEIN", hyp.id),
                {
                    "source_key": key,
                    "target_key": node_key("protein", str(pid)),
                    "relationship_type": "CONCERNS_PROTEIN",
                    "evidence_status": "hypothesis",
                    "source_database": "autonomous_research",
                    "source_record_id": hyp.id,
                    "evidence_ref": {},
                    "confidence": None,
                    "review_status": "recorded",
                },
            )
        for ref in hyp.supporting_evidence or []:
            if isinstance(ref, dict) and ref.get("claim_id"):
                proj.edge(
                    key,
                    node_key("candidate_claim", str(ref["claim_id"])),
                    "SUPPORTED_BY",
                    source_record_id=hyp.id,
                    evidence_ref=ref,
                )
            elif isinstance(ref, dict) and ref.get("gap_id"):
                proj.edge(
                    key,
                    node_key("knowledge_gap", str(ref["gap_id"])),
                    "SUPPORTED_BY",
                    source_record_id=hyp.id,
                    evidence_ref=ref,
                )


def sync_graph(session: Session, *, mode: str = "incremental") -> dict[str, Any]:
    """Diff-sync the projection; unchanged rows are left untouched."""
    started = datetime.now(UTC)
    sync_row = GraphSynchronization(
        graph_version=0, mode=mode, status=GraphSyncStatus.RUNNING.value, started_at=started
    )
    session.add(sync_row)
    session.flush()
    try:
        proj = compute_projection(session)
    except Exception as exc:  # noqa: BLE001
        sync_row.status = GraphSyncStatus.FAILED.value
        sync_row.errors = [f"projection failed: {exc}"][:50]
        sync_row.finished_at = datetime.now(UTC)
        session.commit()
        raise

    version = (
        int(
            session.query(GraphSynchronization)
            .filter(GraphSynchronization.id != sync_row.id)
            .count()
        )
        + 1
    )
    sync_row.graph_version = version

    existing_nodes = {n.node_key: n for n in session.query(GraphNode).all()}
    nodes_created = nodes_updated = nodes_removed = 0
    key_to_id: dict[str, str] = {}
    for key, spec in proj.nodes.items():
        row = existing_nodes.get(key)
        if row is None:
            row = GraphNode(**spec, graph_version=version)
            session.add(row)
            session.flush()
            nodes_created += 1
        else:
            changed = (
                row.display_name != spec["display_name"]
                or row.metadata_json != spec["metadata_json"]
                or row.external_ids != spec["external_ids"]
            )
            if changed:
                row.display_name = spec["display_name"]
                row.metadata_json = spec["metadata_json"]
                row.external_ids = spec["external_ids"]
                row.graph_version = version
                nodes_updated += 1
        key_to_id[key] = row.id
    for key, row in existing_nodes.items():
        if key not in proj.nodes:
            session.delete(row)
            nodes_removed += 1
    session.flush()
    # Rebuild key map after deletions/insertions.
    key_to_id = {n.node_key: n.id for n in session.query(GraphNode).all()}

    existing_edges = {
        (
            _key_of(session, key_to_id, e.source_node_id),
            _key_of(session, key_to_id, e.target_node_id),
            e.relationship_type,
            e.source_record_id,
        ): e
        for e in session.query(GraphEdge).all()
    }
    # key_to_id may miss deleted nodes' edges (cascade-deleted); recompute safely.
    edges_created = edges_updated = edges_removed = 0
    for identity, spec in proj.edges.items():
        source_key, target_key, rel, record_id = identity
        if source_key not in key_to_id or target_key not in key_to_id:
            proj.errors.append(f"edge {identity} references missing node; skipped")
            continue
        existing = existing_edges.get(identity)
        if existing is None:
            session.add(
                GraphEdge(
                    source_node_id=key_to_id[source_key],
                    target_node_id=key_to_id[target_key],
                    relationship_type=rel,
                    evidence_status=spec["evidence_status"],
                    source_database=spec["source_database"],
                    source_record_id=record_id,
                    evidence_ref=spec["evidence_ref"],
                    confidence=spec["confidence"],
                    review_status=spec["review_status"],
                    graph_version=version,
                )
            )
            edges_created += 1
        elif (
            existing.evidence_status != spec["evidence_status"]
            or existing.evidence_ref != spec["evidence_ref"]
            or existing.confidence != spec["confidence"]
            or existing.review_status != spec["review_status"]
        ):
            existing.evidence_status = spec["evidence_status"]
            existing.evidence_ref = spec["evidence_ref"]
            existing.confidence = spec["confidence"]
            existing.review_status = spec["review_status"]
            existing.graph_version = version
            edges_updated += 1
    for identity, edge_row in existing_edges.items():
        if identity not in proj.edges:
            session.delete(edge_row)
            edges_removed += 1
    session.flush()

    sync_row.nodes_created = nodes_created
    sync_row.nodes_updated = nodes_updated
    sync_row.nodes_removed = nodes_removed
    sync_row.edges_created = edges_created
    sync_row.edges_updated = edges_updated
    sync_row.edges_removed = edges_removed
    sync_row.errors = proj.errors[:50]
    sync_row.status = (
        GraphSyncStatus.COMPLETED_WITH_WARNINGS.value
        if proj.errors
        else GraphSyncStatus.COMPLETED.value
    )
    sync_row.finished_at = datetime.now(UTC)
    sync_row.report = {
        "nodes_total": len(proj.nodes),
        "edges_total": len(proj.edges),
        "graph_version": version,
        "mode": mode,
    }
    session.commit()
    session.refresh(sync_row)
    return {
        "sync_id": sync_row.id,
        "graph_version": version,
        "status": sync_row.status,
        "nodes_created": nodes_created,
        "nodes_updated": nodes_updated,
        "nodes_removed": nodes_removed,
        "edges_created": edges_created,
        "edges_updated": edges_updated,
        "edges_removed": edges_removed,
        "errors": proj.errors[:50],
        "finished_at": sync_row.finished_at.isoformat() if sync_row.finished_at else None,
    }


def _key_of(session: Session, key_to_id: dict[str, str], node_id: str) -> str:
    for k, v in key_to_id.items():
        if v == node_id:
            return k
    row = session.get(GraphNode, node_id)
    return row.node_key if row is not None else f"?:{node_id}"


def validate_graph(session: Session) -> dict[str, Any]:
    """Quality report over the stored projection (§3.2)."""
    nodes = session.query(GraphNode).all()
    edges = session.query(GraphEdge).all()
    return validate_graph_data(session, nodes, edges)


def validate_graph_data(
    session: Session, nodes: Sequence[Any], edges: Sequence[Any]
) -> dict[str, Any]:
    """Quality report over already-loaded rows (avoids a second full load
    when the caller — e.g. graph statistics — already fetched the graph)."""
    by_type: dict[str, int] = {}
    for n in nodes:
        by_type[n.entity_type] = by_type.get(n.entity_type, 0) + 1
    by_rel: dict[str, int] = {}
    for e in edges:
        by_rel[e.relationship_type] = by_rel.get(e.relationship_type, 0) + 1
    touched: set[str] = set()
    for e in edges:
        touched.add(e.source_node_id)
        touched.add(e.target_node_id)
    orphans = [n.node_key for n in nodes if n.id not in touched]
    missing_provenance = [
        e.id for e in edges if not e.source_database or e.source_database == "unknown"
    ]
    invalid: list[str] = []
    key_by_id = {n.id: n for n in nodes}
    for e in edges:
        src = key_by_id.get(e.source_node_id)
        dst = key_by_id.get(e.target_node_id)
        if src is None or dst is None:
            invalid.append(e.id)
            continue
        try:
            validate_relationship(e.relationship_type, src.entity_type, dst.entity_type)
        except ValueError:
            invalid.append(e.id)
    seen: set[tuple[str, str, str, str | None]] = set()
    duplicates = 0
    for e in edges:
        ident = (e.source_node_id, e.target_node_id, e.relationship_type, e.source_record_id)
        if ident in seen:
            duplicates += 1
        seen.add(ident)
    latest = (
        session.query(GraphSynchronization)
        .filter(GraphSynchronization.status.like("completed%"))
        .order_by(GraphSynchronization.created_at.desc())
        .first()
    )
    return {
        "total_nodes": len(nodes),
        "nodes_by_type": by_type,
        "total_edges": len(edges),
        "edges_by_relationship": by_rel,
        "orphan_nodes": orphans[:100],
        "orphan_count": len(orphans),
        "missing_provenance_edges": missing_provenance[:100],
        "invalid_edges": invalid[:100],
        "duplicate_edges": duplicates,
        "graph_version": latest.graph_version if latest else 0,
        "last_synchronization": (
            {
                "status": latest.status,
                "finished_at": latest.finished_at.isoformat() if latest.finished_at else None,
                "graph_version": latest.graph_version,
            }
            if latest
            else None
        ),
    }
