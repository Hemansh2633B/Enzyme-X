"""Phase 4 unit tests: retrieval dedup, gap rules, planning templates."""

from __future__ import annotations

from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.research.gaps import detect_gaps, persist_gaps
from enzyme_x.research.planning import plan_questions
from enzyme_x.research.retrieval import (
    FakeSearcher,
    ingest_new_publications,
    publication_identity,
    rank_publications,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def _protein(db, accession: str) -> Protein:
    protein = Protein(
        name=f"enzyme-{accession}",
        uniprot_accession=accession,
        sequence=AA * 10,
        sequence_length=len(AA) * 10,
        source="synthetic_test",
        source_id=f"synth-{accession}",
    )
    db.add(protein)
    db.flush()
    return protein


def test_publication_identity_prefers_doi() -> None:
    record = PublicationRecord(doi="10.1/ABC", pmid="123", title="T")
    assert publication_identity(record) == "doi:10.1/abc"


def test_ingest_dedupes_against_db_and_batch(db) -> None:
    existing = Publication(doi="10.1/exists", title="Old", source="synthetic_test")
    db.add(existing)
    db.commit()
    records = [
        PublicationRecord(doi="10.1/EXISTS", title="dup"),
        PublicationRecord(doi="10.1/new", title="New one"),
        PublicationRecord(doi="10.1/new", title="New one copy"),
        PublicationRecord(title="No identifiers study", publication_year=2024),
    ]
    result = ingest_new_publications(db, records)
    assert result["new_count"] == 2
    assert result["duplicate_count"] == 2
    assert all(p.title for p in result["ingested"])


def test_rank_puts_more_relevant_first() -> None:
    relevant = PublicationRecord(
        doi="10.1/r", title="PETase TPA release kinetics", publication_year=2020
    )
    vague = PublicationRecord(doi="10.1/v", title="Plastic review", publication_year=2025)
    ranked = rank_publications([vague, relevant], query_terms=["petase", "tpa"])
    assert ranked[0].doi == "10.1/r"


def test_fake_searcher_matches_by_substring() -> None:
    searcher = FakeSearcher({"petase": [PublicationRecord(title="x")]})
    assert len(searcher.search("PETase mass loss", limit=5)) == 1
    assert searcher.search("unrelated terms here", limit=5) == []
    assert searcher.calls == ["PETase mass loss", "unrelated terms here"]


def test_gap_detection_on_empty_database(db) -> None:
    from enzyme_x.research.gaps import detect_gaps as run

    gaps = run(db)
    categories = {g["category"] for g in gaps}
    assert "protein" in categories
    assert "machine_learning" in categories
    keys = [g["gap_key"] for g in gaps]
    assert len(keys) == len(set(keys))
    assert all(0.0 <= g["priority_score"] <= 1.0 for g in gaps)


def test_gap_detection_flags_missing_conditions(db) -> None:
    protein = _protein(db, "P11111")
    pub = Publication(doi="10.1/cond", title="No conditions", source="synthetic_test")
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    db.add_all([pub, substrate])
    db.flush()
    db.add(
        Experiment(
            protein_id=protein.id,
            publication_id=pub.id,
            substrate_id=substrate.id,
            endpoint="mass_loss",
            value=3.0,
            unit="%",
            source="synthetic_test",
            source_record_id="exp-nocond",
            evidence_type="experimental",
        )
    )
    db.commit()
    gaps = detect_gaps(db)
    assert any("condition" in g["gap_key"] or "missing" in g["gap_key"] for g in gaps), [
        g["gap_key"] for g in gaps
    ]


def test_persist_gaps_upserts_and_resolves(db) -> None:
    from enzyme_x.database.research_models import ResearchSession

    session_row = ResearchSession(objective="test", status="created")
    db.add(session_row)
    db.commit()
    detected = detect_gaps(db)
    first = persist_gaps(db, session_row.id, detected, iteration_number=1)
    assert first["created"] >= 1
    second = persist_gaps(db, session_row.id, detected, iteration_number=2)
    assert second["created"] == 0
    assert second["updated"] >= 1
    third = persist_gaps(db, session_row.id, [], iteration_number=3)
    assert third["resolved"] >= 1


def test_planning_creates_questions_with_queries_and_criteria(db) -> None:
    _protein(db, "P22222")
    db.commit()
    from enzyme_x.database.research_models import ResearchSession

    session_row = ResearchSession(objective="test", status="created")
    db.add(session_row)
    db.commit()
    detected = detect_gaps(db)
    persist_gaps(db, session_row.id, detected, iteration_number=1)
    from enzyme_x.database.repositories import ResearchRepository

    open_gaps = ResearchRepository(db).gaps_for(session_row.id, limit=50)
    questions = plan_questions(db, session_row.id, None, list(open_gaps), max_questions=2)
    assert 1 <= len(questions) <= 2
    first = questions[0]
    assert first.question.strip()
    assert first.search_queries
    assert first.success_criteria.strip()
    assert first.status == "planned"
    # Deterministic priority order preserved from gap scores.
    scores = [q.priority_score for q in questions]
    assert scores == sorted(scores, reverse=True)
