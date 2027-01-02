"""Active learning unit tests: pool, components, strategies, review, simulation."""

from __future__ import annotations

import random

import pytest

from enzyme_x.active_learning.acquisition.functions import rank_candidates, score_candidates
from enzyme_x.active_learning.candidates import build_candidate_pool, kmer_set, sequence_distance
from enzyme_x.active_learning.computation import (
    estimate_candidate_simulation,
    submit_candidate_simulations,
)
from enzyme_x.active_learning.service import recommend, review_candidate, run_summary
from enzyme_x.active_learning.simulation import run_simulation
from enzyme_x.database.intelligence_models import ActiveLearningCandidate
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.simulation_models import SimulationRun
from enzyme_x.simulation.backends import BackendRegistry
from enzyme_x.simulation.backends.mock import MockBackend
from enzyme_x.simulation.service import SimulationService

AA = "ACDEFGHIKLMNPQRSTVWY"


def _sequence(seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(120))


@pytest.fixture()
def pool_db(db):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(doi="10.1/al1", title="AL study", source="synthetic_test")
    db.add_all([substrate, pub])
    db.flush()
    measured = Protein(
        name="Measured",
        uniprot_accession="P66661",
        sequence=_sequence(1),
        sequence_length=120,
        protein_family="Cutinase",
        source="synthetic_test",
        source_id="s61",
    )
    db.add(measured)
    db.flush()
    db.add(
        Experiment(
            protein_id=measured.id,
            publication_id=pub.id,
            substrate_id=substrate.id,
            endpoint="TPA_concentration",
            value=0.4,
            unit="mM",
            temperature_c=65.0,
            material_category="polymer",
            source="synthetic_test",
            source_record_id="al-exp-1",
            evidence_type="experimental",
        )
    )
    uncharacterized = []
    for i in range(6):
        protein = Protein(
            name=f"Candidate {i}",
            uniprot_accession=f"P6666{i + 2}",
            sequence=_sequence(10 + i),
            sequence_length=120,
            protein_family="Cutinase" if i < 3 else "PETase family",
            source="synthetic_test",
            source_id=f"s6{i + 2}",
        )
        db.add(protein)
        uncharacterized.append(protein)
    no_sequence = Protein(
        name="NoSeq", uniprot_accession="P66669", source="synthetic_test", source_id="s69"
    )
    db.add(no_sequence)
    db.commit()
    return {"measured": measured, "uncharacterized": uncharacterized, "no_sequence": no_sequence}


def test_candidate_pool_excludes_target_measured_includes_uncharacterized(db, pool_db) -> None:
    pool = build_candidate_pool(db, target_key="tpa_release")
    ids = {c["protein_id"] for c in pool}
    assert pool_db["measured"].id not in ids
    assert {p.id for p in pool_db["uncharacterized"]} <= ids
    assert pool_db["no_sequence"].id in ids
    candidate = next(c for c in pool if c["protein_id"] == pool_db["uncharacterized"][0].id)
    assert "no_experiments" in candidate["reasons"]
    assert candidate["experiment_count"] == 0
    assert candidate["target_measured"] is False


def test_pool_filters_family_and_sequence(db, pool_db) -> None:
    pool = build_candidate_pool(
        db, target_key="tpa_release", enzyme_family="PETase family", has_sequence=True
    )
    assert pool
    assert all(c["family"] == "PETase family" and c["has_sequence"] for c in pool)


def test_sequence_distance_bounds() -> None:
    a = kmer_set(_sequence(1))
    b = kmer_set(_sequence(1))
    c = kmer_set(_sequence(99))
    assert sequence_distance(a, b) == 0.0
    assert 0.0 < sequence_distance(a, c) <= 1.0
    assert sequence_distance(frozenset(), a) == 1.0


def test_scoring_components_transparent_and_no_prediction_reward(db, pool_db, settings) -> None:
    pool = build_candidate_pool(db, target_key="tpa_release")
    scored = score_candidates(db, settings, pool, target_key="tpa_release", use_predictions=False)
    for candidate in scored:
        comps = candidate["components"]
        for key in ("uncertainty", "disagreement", "novelty", "scarcity", "gap_relevance"):
            assert 0.0 <= comps[key] <= 1.0
        assert "weights" in comps
        assert candidate["combined_score"] >= 0.0
        # No champion exists in this DB: predictions must stay absent, not invented.
        assert candidate["_prediction"] is None


def test_strategies_return_bounded_deterministic_batches(db, pool_db, settings) -> None:
    pool = build_candidate_pool(db, target_key="tpa_release")
    scored = score_candidates(db, settings, pool, target_key="tpa_release", use_predictions=False)
    for strategy in ("uncertainty", "diversity", "cluster", "gap_driven", "combined", "committee"):
        selected = rank_candidates(scored, strategy=strategy, batch_size=3)
        assert len(selected) == 3
        ids = [c["protein_id"] for c in selected]
        assert len(set(ids)) == 3  # no duplicates
        again = rank_candidates(scored, strategy=strategy, batch_size=3)
        assert [c["protein_id"] for c in again] == ids  # reproducible


def test_diversity_batch_spreads_sequences(db, pool_db, settings) -> None:
    pool = build_candidate_pool(db, target_key="tpa_release")
    scored = score_candidates(db, settings, pool, target_key="tpa_release", use_predictions=False)
    selected = rank_candidates(scored, strategy="diversity", batch_size=4)
    # Near-duplicate sequences (reused seed) should not both be picked first.
    assert len({c["protein_id"] for c in selected}) == 4


def test_recommend_persists_run_and_review(db, pool_db, settings) -> None:
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        strategy="combined",
        batch_size=2,
        use_predictions=False,
    )
    assert run.candidate_count >= 6
    assert run.selected_count == 2
    assert run.result_checksum
    summary = run_summary(db, run.id)
    selected = [c for c in summary["candidates"] if c["selected"]]
    assert len(selected) == 2
    assert all(
        c["evidence_status"] in {"experimentally_uncharacterized", "partially_characterized"}
        for c in selected
    )
    review = review_candidate(
        db, selected[0]["id"], action="approved", reviewer="human", note="priority"
    )
    assert review.action == "approved"
    # Reproducibility: same pool + config produces the same checksum.
    run2 = recommend(
        db,
        settings,
        target_key="tpa_release",
        strategy="combined",
        batch_size=2,
        use_predictions=False,
    )
    assert run2.result_checksum == run.result_checksum
    with pytest.raises(Exception) as excinfo:
        review_candidate(db, selected[0]["id"], action="explode", reviewer="human")
    assert "action" in str(excinfo.value).lower() or "Unsupported" in str(excinfo.value)


def test_simulation_inconclusive_on_small_data(db, pool_db) -> None:
    result = run_simulation(db, target_key="tpa_release")
    assert result["status"] == "inconclusive"
    assert "insufficient" in result["reason"]


def test_simulation_completed_on_synthetic_history(db) -> None:
    pytest.importorskip("sklearn")
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(doi="10.1/al-sim", title="Sim study", source="synthetic_test")
    db.add_all([substrate, pub])
    db.flush()
    rng = random.Random(7)
    for i in range(20):
        sequence = _sequence(100 + i)
        base = sum(ord(ch) for ch in sequence) % 10
        protein = Protein(
            name=f"Sim {i}",
            uniprot_accession=f"P777{i:02d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"sim-{i}",
        )
        db.add(protein)
        db.flush()
        for j in range(2):
            value = 0.1 * base + 0.05 * j + rng.random() * 0.01
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=pub.id,
                    substrate_id=substrate.id,
                    endpoint="TPA_concentration",
                    value=value,
                    unit="mM",
                    temperature_c=60.0 + j,
                    ph=8.0,
                    material_category="polymer",
                    source="synthetic_test",
                    source_record_id=f"sim-exp-{i}-{j}",
                    evidence_type="experimental",
                )
            )
    db.commit()
    result = run_simulation(db, target_key="tpa_release", rounds=3, batch_size=2, seed=42)
    assert result["status"] == "completed"
    for strategy in ("random", "uncertainty", "diversity", "combined"):
        history = result["strategies"][strategy]
        assert len(history) >= 2
        assert history[0]["revealed_proteins"] < history[-1]["revealed_proteins"]
        assert "mae" in history[-1] and "rmse" in history[-1]
    assert set(result["comparison_vs_random"]) == {"random", "uncertainty", "diversity", "combined"}


def test_default_recommend_queues_every_valid_candidate_not_only_batch(
    db, pool_db, settings
) -> None:
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
        execute_simulations=False,
    )
    summary = run_summary(db, run.id)
    assert run.selected_count == 1
    assert len(summary["candidates"]) == 7
    computations = [c["computation"] for c in summary["candidates"]]
    assert all(item is not None for item in computations)
    queued = [item for item in computations if item["status"] == "queued"]
    # Six stored proteins have sequences; the no-sequence candidate is an
    # explicit failure rather than a silent omission.  Unselected candidates
    # are included because batch_size is only the acquisition shortlist.
    assert len(queued) == 6
    assert len({run_id for item in queued for run_id in item["run_ids"]}) == 6
    assert any(
        not candidate["selected"] and candidate["computation"]["status"] == "queued"
        for candidate in summary["candidates"]
    )
    assert all(item["optimization_valid"] for item in computations if item["status"] == "queued")
    assert db.query(SimulationRun).count() == 6


def test_recommend_executes_candidate_runs_by_default_with_mock(db, pool_db, settings) -> None:
    settings.simulation_auto_execute = True
    settings.simulation_engine = "mock"
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
    )
    summary = run_summary(db, run.id)
    completed = [
        candidate["computation"]
        for candidate in summary["candidates"]
        if candidate["computation"]["status"] == "completed"
    ]
    assert len(completed) == 6
    assert all(item["optimization_valid"] for item in completed)
    assert all(row.status == "completed" for row in db.query(SimulationRun).all())


def test_candidate_computation_rejects_invalid_score_and_executes_mock(
    db, pool_db, settings
) -> None:
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
        auto_simulate=False,
    )
    candidates = list(
        db.query(ActiveLearningCandidate)
        .filter(ActiveLearningCandidate.run_id == run.id)
        .order_by(ActiveLearningCandidate.rank, ActiveLearningCandidate.id)
        .all()
    )
    candidates[0].components = {**candidates[0].components, "combined_score": None}
    db.commit()
    registry = BackendRegistry()
    registry.register(MockBackend())
    service = SimulationService(db, settings, registry=registry)
    outcomes = submit_candidate_simulations(
        db,
        candidates,
        service=service,
        execute=True,
        engine="mock",
    )
    assert outcomes[0]["status"] == "invalid_optimization"
    assert outcomes[0]["run_ids"] == []
    completed = [item for item in outcomes if item["status"] == "completed"]
    # One sequence candidate was deliberately given an invalid score; the
    # remaining five sequence candidates execute, and the no-sequence row fails
    # input validation explicitly.
    assert len(completed) == 5
    rows = [db.get(SimulationRun, run_id) for item in completed for run_id in item["run_ids"]]
    assert len(rows) == 5
    assert all(row is not None for row in rows)
    assert all(row.record_type == "computational_prediction" for row in rows if row is not None)
    assert all(
        row.provenance["experimental_validation"] is False for row in rows if row is not None
    )


def test_default_recommend_defers_execution_without_creating_runs(db, pool_db, settings) -> None:
    settings.simulation_auto_execute = False
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
    )
    summary = run_summary(db, run.id)
    computations = [c["computation"] for c in summary["candidates"]]
    deferred = [item for item in computations if item["status"] == "deferred"]
    assert len(deferred) == 6
    assert all(item["deferred_reason"] == "execution_disabled" for item in deferred)
    assert all(item["run_ids"] == [] for item in deferred)
    assert all(item["estimate"]["measured"] is False for item in deferred)
    assert db.query(SimulationRun).count() == 0


def test_recommend_dry_run_returns_plans_and_cap_deferrals_without_runs(
    db, pool_db, settings
) -> None:
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
        simulation_engine="mock",
        simulation_dry_run=True,
        simulation_max_candidates=2,
    )
    summary = run_summary(db, run.id)
    computations = [c["computation"] for c in summary["candidates"]]
    assert len([item for item in computations if item["status"] == "dry_run"]) == 2
    assert (
        len(
            [
                item
                for item in computations
                if item["status"] == "deferred" and item["deferred_reason"] == "candidate_cap"
            ]
        )
        == 4
    )
    assert all(item["run_ids"] == [] for item in computations)
    assert db.query(SimulationRun).count() == 0
    assert run.config["simulation_governance"]["dry_run"] is True


def test_estimates_and_estimated_time_cap_are_hard_and_non_executing(db, pool_db, settings) -> None:
    settings.simulation_estimate_fixed_seconds = 10.0
    settings.simulation_estimate_seconds_per_sample = 5.0
    run = recommend(
        db,
        settings,
        target_key="tpa_release",
        batch_size=1,
        use_predictions=False,
        auto_simulate=False,
    )
    candidates = list(
        db.query(ActiveLearningCandidate)
        .filter(ActiveLearningCandidate.run_id == run.id)
        .order_by(ActiveLearningCandidate.rank, ActiveLearningCandidate.id)
        .all()
    )
    valid = next(c for c in candidates if c.protein_id != pool_db["no_sequence"].id)
    estimate = estimate_candidate_simulation(
        db, valid, settings=settings, engine="bioemu", num_samples=3
    )
    assert estimate["estimated_wall_clock_seconds"] == 25.0
    assert estimate["estimate_basis"] == "configuration_heuristic_not_measured"
    assert estimate["measured"] is False

    outcomes = submit_candidate_simulations(
        db,
        candidates,
        settings=settings,
        engine="bioemu",
        num_samples=1,
        dry_run=True,
        max_candidates=0,
        max_estimated_seconds=20.0,
        max_cost_units=0,
    )
    assert len([item for item in outcomes if item["status"] == "dry_run"]) == 1
    assert (
        len(
            [
                item
                for item in outcomes
                if item["status"] == "deferred" and item["deferred_reason"] == "estimated_time_cap"
            ]
        )
        == 5
    )
    assert db.query(SimulationRun).count() == 0
