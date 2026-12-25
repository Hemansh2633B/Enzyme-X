"""Integration: full EGIR journey (deterministic, offline).

FakeSearcher returns a publication carrying structured evidence for a
seeded synthetic protein. The orchestrator must: create a session,
detect gaps, plan questions, ingest metadata only, extract candidate
claims, verify + audit them, rebuild datasets via Phase 3, record a
scorecard, and terminate at the iteration cap. A human then reviews +
applies the verified claim through governance, and the API/CLI expose
the same state.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.config import reset_settings_cache
from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.models import Protein, Substrate
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.research.orchestrator import ResearchOrchestrator
from enzyme_x.research.retrieval import FakeSearcher

AA = "ACDEFGHIKLMNPQRSTVWY"


@pytest.fixture()
def seeded_protein(db):
    protein = Protein(
        name="Synthetic PETase",
        uniprot_accession="P44444",
        sequence=AA * 12,
        sequence_length=len(AA) * 12,
        source="synthetic_test",
        source_id="synth-P44444",
    )
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    db.add_all([protein, substrate])
    db.commit()
    return protein


def _fake_searcher(accession: str) -> FakeSearcher:
    record = PublicationRecord(
        source="fake",
        source_id="fake-1",
        doi="10.9999/fake.petase",
        title="PETase TPA release from PET film at elevated temperature",
        abstract=(
            "We report TPA release during incubation of PET film with the "
            "enzyme at 70 degrees C and pH 8. Product formation was "
            "quantified over time."
        ),
        citation_metadata={
            "structured_evidence": [
                {
                    "protein_uniprot_accession": accession,
                    "substrate": "PET",
                    "material_category": "polymer",
                    "endpoint": "TPA_concentration",
                    "value": 0.5,
                    "unit": "mM",
                    "conditions": {
                        "temperature_c": 70.0,
                        "ph": 8.0,
                        "duration_value": 72.0,
                        "duration_unit": "h",
                    },
                    "extracted_text": (
                        "TPA concentration reached 0.5 mM after incubation of "
                        "PET film at 70 C and pH 8.0 for 72 hours."
                    ),
                }
            ]
        },
    )
    return FakeSearcher(handler=lambda query, limit: [record])


def test_full_egir_journey(db, seeded_protein, settings) -> None:
    orchestrator = ResearchOrchestrator(db, settings=settings, searcher=_fake_searcher("P44444"))
    session_row = orchestrator.create_session("Find PET TPA-release evidence for P44444")
    finished = orchestrator.run(session_row.id, max_iterations=1)
    assert finished.status == "completed"
    assert finished.current_iteration == 1

    repo = ResearchRepository(db)
    gaps = repo.gaps_for(session_row.id)
    assert gaps  # empty-index / ML gaps detected
    questions = repo.questions_for(session_row.id)
    assert questions
    searches = repo.searches_for(session_row.id)
    assert searches and sum(s.new_count for s in searches) == 1

    claims = repo.claims_for(session_row.id)
    assert claims, "structured evidence must produce candidate claims"
    measurement = [c for c in claims if c.value is not None]
    assert measurement, "expected at least one numeric candidate claim"
    top = measurement[0]
    assert top.status == "verified"
    assert top.eligibility["eligible_for_experiment"] is True
    assert top.verification["mapped_target"] == "tpa_release"

    iterations = repo.iterations_for(session_row.id)
    assert len(iterations) == 1
    assert iterations[0].result == "new_evidence_discovered"
    assert "evidence" in iterations[0].scorecard

    executions = repo.executions_for(session_row.id)
    roles = {e.agent_role for e in executions}
    assert {"supervisor", "researcher", "extractor", "critic", "auditor"} <= roles

    hypotheses = repo.hypotheses_for(session_row.id)
    assert hypotheses  # proposed from gaps (ML evidence gap)
    assert all(h.status == "proposed" for h in hypotheses)

    summary = orchestrator.session_summary(session_row.id)
    assert summary["indicators"]["evidence"]["verified_claims"] >= 1
    assert summary["open_gaps"] >= 0


def test_second_iteration_is_resumable_and_dedupes(db, seeded_protein, settings) -> None:
    orchestrator = ResearchOrchestrator(db, settings=settings, searcher=_fake_searcher("P44444"))
    session_row = orchestrator.create_session("Resume test")
    orchestrator.run(session_row.id, max_iterations=1)
    repo = ResearchRepository(db)
    claims_first = len(repo.claims_for(session_row.id))
    assert claims_first >= 1
    # Running again with a fresh orchestrator must not duplicate claims:
    # dedup_key is global and search hits are deduplicated by query.
    orchestrator2 = ResearchOrchestrator(db, settings=settings, searcher=_fake_searcher("P44444"))
    orchestrator2.run(session_row.id, max_iterations=2)
    claims_after = len(repo.claims_for(session_row.id))
    assert claims_after == claims_first


def test_governance_journey_and_api(db, seeded_protein, settings, session_factory) -> None:
    from enzyme_x.research.governance import apply_claim, review_claim

    orchestrator = ResearchOrchestrator(db, settings=settings, searcher=_fake_searcher("P44444"))
    session_row = orchestrator.create_session("Governance journey")
    orchestrator.run(session_row.id, max_iterations=1)
    repo = ResearchRepository(db)
    claim = [c for c in repo.claims_for(session_row.id) if c.value is not None][0]

    review_claim(db, claim.id, reviewer="human", action="accepted", rationale="verified source")
    experiment = apply_claim(db, claim.id, actor="human")
    assert experiment.normalized_value == pytest.approx(0.5)
    assert experiment.source == "autonomous_research_candidate"

    decisions = repo.decisions_for(session_row.id)
    types = {d.decision_type for d in decisions}
    assert "claim_review:accepted" in types
    assert "claim_applied" in types

    client = TestClient(create_app(session_factory=session_factory))
    detail = client.get(f"/api/v1/research/sessions/{session_row.id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["indicators"]["evidence"]["applied_experiments"] == 1
    claims_resp = client.get(f"/api/v1/research/sessions/{session_row.id}/claims")
    assert claims_resp.status_code == 200
    assert any(c["id"] == claim.id for c in claims_resp.json())
    gaps_resp = client.get(f"/api/v1/research/sessions/{session_row.id}/gaps")
    assert gaps_resp.status_code == 200 and gaps_resp.json()
    prompts = client.get("/api/v1/research/agents/prompts")
    assert prompts.status_code == 200 and len(prompts.json()) == 8
    providers = client.get("/api/v1/research/agents/providers")
    assert providers.status_code == 200 and providers.json()["enabled"] is False
    missing = client.get("/api/v1/research/sessions/nope")
    assert missing.status_code == 404


def test_cli_research_group_shape(settings, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    runner = CliRunner()
    help_result = runner.invoke(cli_app, ["research", "--help"])
    assert help_result.exit_code == 0, help_result.output
    for command in ("query", "start", "run", "status", "sessions", "claims", "review", "apply"):
        assert command in help_result.output
    agents_help = runner.invoke(cli_app, ["agents", "--help"])
    assert agents_help.exit_code == 0, agents_help.output
    assert "providers" in agents_help.output
    assert "prompts" in agents_help.output
    reset_settings_cache()
