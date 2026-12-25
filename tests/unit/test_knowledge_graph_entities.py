"""Builder coverage across every entity kind + dashboard statistics shapes.

Seeds organisms, claims (Phase 1 + Phase 4), research objects, protein
<ntelligence artifacts, prediction datasets/models/logs so the graph
projection exercises every builder section on a rich database.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app
from enzyme_x.database.models import (
    EvidenceClaim,
    Experiment,
    Organism,
    Protein,
    Publication,
    Substrate,
)
from enzyme_x.database.prediction_models import (
    DatasetObservation,
    PredictionDataset,
    PredictionLog,
    PredictionTarget,
    RegisteredModel,
    TrainingRun,
)
from enzyme_x.database.protein_models import ProteinEmbedding, ProteinStructure
from enzyme_x.database.research_models import (
    CandidateClaim,
    KnowledgeGap,
    ResearchHypothesis,
    ResearchQuestion,
    ResearchSession,
)
from enzyme_x.knowledge_graph.builder import sync_graph, validate_graph
from enzyme_x.knowledge_graph.dashboard import (
    dataset_coverage,
    overview,
    prediction_statistics,
    protein_statistics,
    publication_statistics,
    research_statistics,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


@pytest.fixture()
def rich(db):
    organism = Organism(scientific_name="Ideonella sakaiensis", source="synthetic_test")
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(
        doi="10.1/rich1",
        title="Rich study",
        source="synthetic_test",
        publication_year=2023,
        journal="Test Journal",
    )
    protein = Protein(
        name="Rich PETase",
        uniprot_accession="P90001",
        sequence=AA * 10,
        sequence_length=len(AA) * 10,
        protein_family="PETase family",
        organism_id=None,
        source="synthetic_test",
        source_id="synth-P90001",
    )
    db.add_all([organism, substrate, pub, protein])
    db.flush()
    protein.organism_id = organism.id
    experiment = Experiment(
        protein_id=protein.id,
        publication_id=pub.id,
        substrate_id=substrate.id,
        endpoint="TPA_concentration",
        value=0.7,
        unit="mM",
        normalized_value=0.7,
        normalized_unit="mM",
        temperature_c=70.0,
        ph=8.0,
        material_category="polymer",
        source="synthetic_test",
        source_record_id="rich-exp-1",
        evidence_type="experimental",
        degradation_products=["TPA"],
    )
    db.add(experiment)
    db.flush()

    # Phase 1 evidence claim linked to protein + publication.
    db.add(
        EvidenceClaim(
            claim_id="claim_rich_1",
            dedup_key="dedup-rich-1",
            claim_type="activity",
            evidence_type="experimental",
            content="PETase releases TPA from PET film",
            source_location="Results para 2",
            extraction_method="synthetic_test",
            review_status="accepted",
            source_database="synthetic_test",
            protein_id=protein.id,
            publication_id=pub.id,
            confidence=0.9,
        )
    )

    # Protein <ntelligence artifacts: embedding metadata + structure.
    db.add(
        ProteinEmbedding(
            protein_id=protein.id,
            sequence_sha256="a" * 64,
            cache_key="rich-cache-key",
            model_name="esm2",
            model_id="facebook/esm2_t33_650M_UR50D",
            dimension=1280,
            pooling="mean",
            model_type="protein_language_model",
            artifact_path="",
            artifact_checksum="b" * 64,
        )
    )
    db.add(
        ProteinStructure(
            protein_id=protein.id,
            external_id="AF-P90001",
            source="alphafold",
            classification="predicted",
        )
    )

    # Phase 3 modelling objects. PredictionDataset.target_key FK ->
    # prediction_targets (Phase 7 FK enforcement): parent row first.
    if db.query(PredictionTarget).filter_by(target_key="tpa_release").first() is None:
        db.add(
            PredictionTarget(
                target_key="tpa_release",
                name="TPA release",
                dimension="tpa_concentration",
                canonical_unit="mM",
            )
        )
        db.flush()
    dataset = PredictionDataset(target_key="tpa_release", version=1, status="ready")
    db.add(dataset)
    db.flush()
    db.add(
        DatasetObservation(
            dataset_id=dataset.id,
            row_index=0,
            experiment_id=experiment.id,
            protein_id=protein.id,
            publication_id=pub.id,
            replicate_group_key="grp-1",
            value_normalized=0.7,
            unit_canonical="mM",
            aggregation="mean",
        )
    )
    run = TrainingRun(
        run_key="run-rich-1",
        target_key="tpa_release",
        dataset_id=dataset.id,
        model_key="rf-rich",
        status="completed",
        feature_config_id="feat-rich-1",
        split_strategy="group_kfold",
    )
    db.add(run)
    db.flush()
    model = RegisteredModel(
        model_key="rf-rich-v1",
        run_id=run.id,
        target_key="tpa_release",
        version=1,
        status="champion",
    )
    db.add(model)
    db.flush()
    db.add(
        PredictionLog(
            model_id=model.id,
            target_key="tpa_release",
            protein_id=protein.id,
            prediction=0.55,
            interval_lower=0.3,
            interval_upper=0.8,
            domain_status="in_domain",
        )
    )

    # Phase 4 research objects.
    session_row = ResearchSession(objective="Rich research session", status="completed")
    db.add(session_row)
    db.flush()
    db.add(
        ResearchQuestion(
            session_id=session_row.id,
            question="Which PETases release TPA fastest?",
        )
    )
    hypothesis = ResearchHypothesis(
        session_id=session_row.id,
        statement="Family PETase enzymes release TPA above 0.5 mM at 70C",
        status="supported",
        protein_ids=[protein.id],
    )
    db.add(hypothesis)
    db.add(
        KnowledgeGap(
            gap_key="gap-rich-1",
            category="missing_measurement",
            title="No MHET data for rich protein",
            description="Rich protein lacks MHET measurements",
            status="open",
            related_protein_ids=[protein.id],
        )
    )
    db.add(
        CandidateClaim(
            session_id=session_row.id,
            claim_type="measurement",
            dedup_key="cand-rich-1",
            status="eligible",
            evidence_category="directly_retrieved_measurement",
            protein_id=protein.id,
            publication_id=pub.id,
            endpoint="TPA_concentration",
            value=0.7,
            unit="mM",
            confidence=0.8,
        )
    )
    db.commit()
    return {"protein": protein, "pub": pub, "experiment": experiment, "model": model}


def test_builder_covers_all_entity_kinds(db, rich) -> None:
    result = sync_graph(db)
    assert result["status"] in {"completed", "completed_with_warnings"}, result
    report = validate_graph(db)
    assert report["invalid_edges"] == []
    types_present = set(report["nodes_by_type"])
    expected = {
        "protein",
        "organism",
        "publication",
        "substrate",
        "experimental_measurement",
        "experimental_assay",
        "scientific_claim",
        "candidate_claim",
        "protein_embedding",
        "protein_structure",
        "prediction",
        "regression_model",
        "training_dataset",
        "research_session",
        "research_hypothesis",
        "knowledge_gap",
    }
    missing = expected - types_present
    assert not missing, f"missing node types: {missing} (present: {sorted(types_present)})"
    rels = set(report["edges_by_relationship"])
    assert {"MEASURES", "TRAINED_ON", "CONCERNS_PROTEIN", "BELONGS_TO_SESSION"} <= rels


def test_dashboard_statistics_shapes(db, rich) -> None:
    ov = overview(db)
    assert ov["proteins_total"] == 1
    assert ov["experiments_total"] == 1
    assert ov["publications_total"] == 1

    cov = dataset_coverage(db)
    assert cov["experiments_by_endpoint"]["TPA_concentration"] == 1
    assert cov["experiments_total"] == 1
    assert cov["missing_metadata"]["without_unit"] == 0

    prot = protein_statistics(db)
    assert prot["total"] == 1
    assert prot["with_sequence"] == 1
    assert prot["proteins_by_family"]

    pubs = publication_statistics(db)
    assert pubs["total"] == 1
    assert pubs["with_doi"] == 1

    preds = prediction_statistics(db)
    assert preds["predictions_total"] == 1
    assert preds["registered_models"] == 1
    assert preds["models_total"] == 1
    assert preds["champion_models"] == 1
    assert preds["champions_by_target"]["tpa_release"]["model_key"] == "rf-rich-v1"

    research = research_statistics(db)
    assert research["sessions_total"] == 1
    assert research["gaps_total"] == 1
    assert research["hypotheses_total"] == 1
    assert research["hypotheses_supported"] == 1
    assert research["claims_total"] >= 1


def test_dashboard_statistics_api(db, rich, session_factory) -> None:
    client = TestClient(create_app(session_factory=session_factory))
    for path, key in [
        ("/api/v1/dashboard/protein-statistics", "total"),
        ("/api/v1/dashboard/publication-statistics", "total"),
        ("/api/v1/dashboard/prediction-statistics", "predictions_total"),
        ("/api/v1/dashboard/research-statistics", "sessions_total"),
        ("/api/v1/dashboard/dataset-coverage", "experiments_by_endpoint"),
        ("/api/v1/dashboard/overview", "proteins_total"),
    ]:
        resp = client.get(path)
        assert resp.status_code == 200, (path, resp.text)
        assert key in resp.json(), (path, resp.json())
