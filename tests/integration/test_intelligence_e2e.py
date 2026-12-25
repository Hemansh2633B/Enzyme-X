"""End-to-end Phase 5+6 journey (§26): graph -> AL -> evidence -> Phase 3 -> graph.

Deterministic and offline. Synthetic records use source="synthetic_test" and
never enter this test's real datasets beyond the throwaway test DB.
"""

from __future__ import annotations

import base64
import random

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.config import reset_settings_cache
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.repositories import IntelligenceRepository
from enzyme_x.evidence_integration.service import (
    create_import,
    promote_import,
    review_record,
    validate_import,
)
from enzyme_x.knowledge_graph.builder import sync_graph, validate_graph
from enzyme_x.knowledge_graph.query import get_node, subgraph

AA = "ACDEFGHIKLMNPQRSTVWY"


def _sequence(seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(120))


@pytest.fixture()
def world(db):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(
        doi="10.1/e2e", title="E2E study", source="synthetic_test", publication_year=2024
    )
    db.add_all([substrate, pub])
    db.flush()
    measured = Protein(
        name="Measured PETase",
        uniprot_accession="P10001",
        sequence=_sequence(1),
        sequence_length=120,
        protein_family="PETase family",
        source="synthetic_test",
        source_id="e2e-1",
    )
    db.add(measured)
    db.flush()
    db.add(
        Experiment(
            protein_id=measured.id,
            publication_id=pub.id,
            substrate_id=substrate.id,
            endpoint="TPA_concentration",
            value=0.5,
            unit="mM",
            temperature_c=70.0,
            ph=8.0,
            material_category="polymer",
            source="synthetic_test",
            source_record_id="e2e-exp-1",
            evidence_type="experimental",
        )
    )
    candidates = []
    for i in range(5):
        protein = Protein(
            name=f"Candidate {i}",
            uniprot_accession=f"P1000{i + 2}",
            sequence=_sequence(20 + i),
            sequence_length=120,
            protein_family="PETase family",
            source="synthetic_test",
            source_id=f"e2e-c{i}",
        )
        db.add(protein)
        candidates.append(protein)
    db.commit()
    return {"substrate": substrate, "pub": pub, "measured": measured, "candidates": candidates}


def test_graph_to_al_to_evidence_to_phase3_to_graph(db, world, settings, session_factory) -> None:
    from enzyme_x.active_learning.service import recommend, run_summary
    from enzyme_x.prediction.service import PredictionService

    # 1-4. Build + validate graph, query neighbourhood.
    sync = sync_graph(db)
    assert sync["status"] in {"completed", "completed_with_warnings"}
    report = validate_graph(db)
    assert report["total_nodes"] >= 10
    assert report["invalid_edges"] == []
    detail = get_node(db, f"protein:{world['measured'].id}")
    assert detail["entity_type"] == "protein"
    neighbourhood = subgraph(db, f"protein:{world['measured'].id}", depth=2, limit=100)
    assert len(neighbourhood["nodes"]) >= 5

    # 5-9. Candidate pool + two acquisition strategies compared.
    from enzyme_x.active_learning.candidates import build_candidate_pool

    pool = build_candidate_pool(db, target_key="tpa_release")
    pool_ids = {c["protein_id"] for c in pool}
    assert {p.id for p in world["candidates"]} <= pool_ids
    assert world["measured"].id not in pool_ids
    unc_run = recommend(
        db,
        settings,
        target_key="tpa_release",
        strategy="uncertainty",
        batch_size=2,
        use_predictions=False,
    )
    div_run = recommend(
        db,
        settings,
        target_key="tpa_release",
        strategy="diversity",
        batch_size=2,
        use_predictions=False,
    )
    unc_summary = run_summary(db, unc_run.id)
    div_summary = run_summary(db, div_run.id)
    assert len([c for c in unc_summary["candidates"] if c["selected"]]) == 2
    assert len([c for c in div_summary["candidates"] if c["selected"]]) == 2
    # Every selected candidate carries transparent components + rationale.
    for cand in unc_summary["candidates"]:
        assert "uncertainty" in cand["components"]
        assert cand["rationale"]

    # 10-13. Import synthetic evidence for a candidate protein, validate, review.
    target_protein = world["candidates"][0]
    csv_text = (
        "accession,substrate,endpoint,value,unit,doi,temperature_c,ph,reaction_temperature\n"
        f"{target_protein.uniprot_accession},PET,TPA_concentration,0.8,mM,10.1/e2e-import,70,8.0,70\n"
    )
    # reaction_temperature alias ambiguity resolved by explicit mapping below.
    import_row = create_import(
        db,
        settings=settings,
        filename="e2e.csv",
        raw=csv_text.encode(),
        source_name="synthetic_test_upload",
        explicit_mapping={"temperature_c": "temperature_c"},
    )
    validate_import(db, import_row.id)
    record = IntelligenceRepository(db).import_records(import_row.id)[0]
    assert record.status == "pending_review", record.issues
    review_record(db, record.id, action="accept", reviewer="test-reviewer", note="fixture review")

    # 14-15. Phase 3 evaluation interface + historical preservation.
    service = PredictionService(db, settings=settings)
    service.register_targets()
    before = service.build_dataset("tpa_release")
    promoted = promote_import(
        db, import_row.id, settings=settings, actor="test-reviewer", rebuild=True
    )
    assert promoted["added_experiments"]
    assert promoted["rebuild"]["tpa_release"]["dataset_id"] != before["id"]

    # 16-17. Graph resync shows the new evidence.
    sync2 = sync_graph(db)
    assert sync2["edges_created"] >= 1 or sync2["nodes_created"] >= 1
    protein_detail = get_node(db, f"protein:{target_protein.id}")
    outgoing_types = {e["relationship_type"] for e in protein_detail["outgoing"]}
    assert "INVESTIGATED_IN" in outgoing_types


def test_api_graph_dashboard_al_evidence(db, world, settings, session_factory) -> None:
    sync_graph(db)
    client = TestClient(create_app(session_factory=session_factory))

    overview = client.get("/api/v1/graph/overview")
    assert overview.status_code == 200, overview.text
    assert overview.json()["nodes"] >= 10
    quality = client.get("/api/v1/graph/quality")
    assert quality.status_code == 200 and quality.json()["total_nodes"] >= 10
    nodes = client.get("/api/v1/graph/nodes", params={"entity_type": "protein"})
    assert nodes.status_code == 200 and nodes.json()["count"] >= 6
    node_id = nodes.json()["items"][0]["node_key"]
    detail = client.get(f"/api/v1/graph/nodes/{node_id}")
    assert detail.status_code == 200
    neighbours = client.get(f"/api/v1/graph/nodes/{node_id}/neighbors")
    assert neighbours.status_code == 200
    missing = client.get("/api/v1/graph/nodes/protein:nope")
    assert missing.status_code == 404

    dash = client.get("/api/v1/dashboard/overview")
    assert dash.status_code == 200
    assert dash.json()["proteins_total"] >= 6
    coverage = client.get("/api/v1/dashboard/dataset-coverage")
    assert coverage.status_code == 200
    assert "experiments_by_endpoint" in coverage.json()

    recommend = client.post(
        "/api/v1/active-learning/recommend",
        json={
            "target_key": "tpa_release",
            "strategy": "combined",
            "batch_size": 2,
            "use_predictions": False,
        },
    )
    assert recommend.status_code == 200, recommend.text
    run_id = recommend.json()["run_id"]
    listed = client.get("/api/v1/active-learning/recommendations")
    assert listed.status_code == 200 and listed.json()
    candidates = client.get("/api/v1/active-learning/candidates", params={"run_id": run_id})
    assert candidates.status_code == 200 and candidates.json()["items"]
    candidate_id = candidates.json()["items"][0]["id"]
    reviewed = client.post(
        f"/api/v1/active-learning/recommendations/{run_id}/candidates/{candidate_id}/review",
        json={"action": "deferred", "reviewer": "api-test"},
    )
    assert reviewed.status_code == 200, reviewed.text

    csv_text = (
        "accession,substrate,endpoint,value,unit,doi\n"
        "P10002,PET,TPA_concentration,0.3,mM,10.1/api-import\n"
    )
    created = client.post(
        "/api/v1/evidence/imports",
        json={
            "source_name": "api_test",
            "filename": "api.csv",
            "content_base64": base64.b64encode(csv_text.encode()).decode(),
        },
    )
    assert created.status_code == 201, created.text
    import_id = created.json()["id"]
    validated = client.post(f"/api/v1/evidence/imports/{import_id}/validate")
    assert validated.status_code == 200, validated.text
    fetched = client.get(f"/api/v1/evidence/imports/{import_id}")
    assert fetched.status_code == 200
    records = fetched.json()["records"]
    assert records and records[0]["status"] == "pending_review"
    reviewed_record = client.post(
        f"/api/v1/evidence/imports/{import_id}/records/{records[0]['id']}/review",
        json={"action": "accept", "reviewer": "api-test"},
    )
    assert reviewed_record.status_code == 200, reviewed_record.text
    promoted = client.post(
        f"/api/v1/evidence/imports/{import_id}/promote",
        json={"actor": "api-test", "rebuild": False},
    )
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["added_experiments"]
    versions = client.get("/api/v1/datasets/versions")
    assert versions.status_code == 200


def test_cli_intelligence_groups(settings, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", f"sqlite:///{tmp_path / 'cli56.db'}")
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    runner = CliRunner()
    init = runner.invoke(cli_app, ["init"])
    assert init.exit_code == 0, init.output
    for args, needle in [
        (["graph", "--help"], "sync"),
        (["active-learning", "--help"], "recommend"),
        (["evidence", "--help"], "import"),
        (["dashboard", "doctor"], "Dashboard backend OK"),
        (["graph", "sync"], "nodes_created"),
        (["graph", "validate"], "total_nodes"),
        (["graph", "stats"], "most_connected"),
        (["active-learning", "simulate", "--target", "tpa_release"], "inconclusive"),
        (["datasets", "versions"], "Dataset versions"),
    ]:
        result = runner.invoke(cli_app, args)
        assert result.exit_code == 0, (args, result.output)
        assert needle in result.output, (args, result.output)
    reset_settings_cache()


def test_evidence_imports_list_route_not_shadowed(db, world, settings, session_factory) -> None:
    """Regression: GET /evidence/imports must not be captured by
    GET /evidence/{claim_id} (route registration order)."""
    client = TestClient(create_app(session_factory=session_factory))
    csv_text = "accession,value,unit,endpoint\nP10002,0.3,mM,TPA_concentration\n"
    created = client.post(
        "/api/v1/evidence/imports",
        json={
            "source_name": "route_test",
            "filename": "route.csv",
            "content_base64": base64.b64encode(csv_text.encode()).decode(),
        },
    )
    assert created.status_code == 201, created.text
    listed = client.get("/api/v1/evidence/imports")
    assert listed.status_code == 200, listed.text
    assert any(row["id"] == created.json()["id"] for row in listed.json())
    missing = client.get("/api/v1/evidence/no-such-claim")
    assert missing.status_code == 404
