"""Sprint 6 research tests: cycle, iteration manager, budgets, plateau,
comparison, reporting, HPC workload submission, CLI/API surface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.database.models import Protein
from enzyme_x.database.research_models import ResearchIteration
from enzyme_x.research.comparison import compare_iterations
from enzyme_x.research.cycle import ResearchCycle, prioritise_computation
from enzyme_x.research.iterations import IterationManager, detect_plateau, propose_self_improvements
from enzyme_x.research.report import build_report, render_markdown


def _make_session(db, *, budget: dict | None = None) -> dict:
    return IterationManager(db).create(
        objective="Which sequence clusters lack PET degradation evidence?",
        budget=budget,
    )


# -- cycle stages ---------------------------------------------------------------


def test_cycle_gap_and_question_stages(db) -> None:
    cycle = ResearchCycle(db)
    gaps_result = cycle.run_stage("knowledge_gap_identification")
    assert gaps_result.status == "completed"
    assert "gap_count" in gaps_result.output
    q = cycle.run_stage("research_question", {"objective": "What is known about PETase family X?"})
    assert q.status == "completed"
    assert q.evidence_class == "hypothesis"


def test_cycle_human_review_gate_never_auto_approves(db) -> None:
    cycle = ResearchCycle(db)
    result = cycle.run_stage("human_review", {"pending": {"claim_id": "x"}})
    assert result.status == "awaiting_human_review"


def test_cycle_prediction_stage_fails_honestly_without_model(db, settings) -> None:
    protein = Protein(
        name="NoModel",
        sequence="ACDE" * 30,
        sequence_length=120,
        source="synthetic_test",
        source_id="s6-nomodel",
    )
    db.add(protein)
    db.commit()
    cycle = ResearchCycle(db, settings=settings)
    result = cycle.run_stage(
        "prediction_uncertainty", {"protein_id": protein.id, "target_key": "tpa_release"}
    )
    # No champion/dataset in this DB: fail honestly, never fabricate a number.
    assert result.status == "failed"
    pi = cycle.run_stage("protein_intelligence", {"protein_id": protein.id})
    assert pi.status == "completed"


def test_prioritisation_orders_cheap_before_expensive() -> None:
    actions = [
        {"kind": "structure_prediction", "estimated_cost_units": 50},
        {"kind": "evidence_retrieval", "estimated_cost_units": 1},
        {"kind": "embedding_reuse", "estimated_cost_units": 2},
        {"kind": "structure_retrieval", "estimated_cost_units": 1},
    ]
    ordered = prioritise_computation(actions)
    kinds = [a["kind"] for a in ordered]
    assert kinds.index("evidence_retrieval") < kinds.index("structure_prediction")
    assert kinds.index("structure_retrieval") < kinds.index("structure_prediction")
    assert [a["priority_rank"] for a in ordered] == [1, 2, 3, 4]


# -- iteration manager + budgets -------------------------------------------------


def test_iteration_manager_create_pause_resume(db) -> None:
    created = _make_session(db, budget={"max_tasks": 5})
    sid = created["session_id"]
    manager = IterationManager(db)
    paused = manager.pause(sid)
    assert paused["status"] == "paused"
    with pytest.raises(DataValidationError):
        manager.start_iteration(sid)
    resumed = manager.resume(sid)
    assert resumed["status"] == "created"
    with pytest.raises(DataValidationError):
        manager.resume(sid)  # only paused sessions resume


def test_budget_refuses_before_execution(db) -> None:
    created = _make_session(db, budget={"max_tasks": 1})
    sid = created["session_id"]
    manager = IterationManager(db)
    check = manager.check_budget(sid, planned_tasks=2)
    assert check["allowed"] is False and check["enforced"] is True
    with pytest.raises(DataValidationError):
        manager.start_iteration(sid, planned_tasks=2)


def test_plateau_detection_and_self_improvement_proposals(db) -> None:
    created = _make_session(db)
    sid = created["session_id"]
    for number, mae in ((1, 0.50), (2, 0.495), (3, 0.494), (4, 0.4935)):
        db.add(
            ResearchIteration(
                session_id=sid,
                number=number,
                state="completed",
                objective="plateau probe",
                indicators_after={"mae": mae},
                scorecard={},
            )
        )
    db.commit()
    plateau = detect_plateau(db, sid)
    assert plateau["plateau_detected"] is True
    assert plateau["proposed_directions"]
    proposals = propose_self_improvements(db, sid)
    assert all(p["auto_apply"] is False for p in proposals["proposals"])
    assert any("Locked-test" in g for g in proposals["guardrails"])


def test_iteration_comparison_flags_confounds(db) -> None:
    created = _make_session(db)
    sid = created["session_id"]
    it_a = ResearchIteration(
        session_id=sid,
        number=1,
        state="completed",
        objective="x",
        indicators_before={"mae": 0.6},
        indicators_after={"mae": 0.5, "dataset_version": "v1"},
    )
    it_b = ResearchIteration(
        session_id=sid,
        number=2,
        state="completed",
        objective="x",
        indicators_before={"mae": 0.5},
        indicators_after={"mae": 0.4, "dataset_version": "v2"},
    )
    db.add_all([it_a, it_b])
    db.commit()
    comparison = compare_iterations(db, it_a.id, it_b.id)
    assert comparison["confounded"] is True
    assert comparison["confounds"]  # dataset change named explicitly
    exported = IterationManager(db).export_iteration(it_b.id)
    assert exported["iteration_id"] == it_b.id


def test_report_generation_is_evidence_classed(db) -> None:
    created = _make_session(db)
    sid = created["session_id"]
    report = build_report(db, session_id=sid)
    assert report["content_sha256"]
    assert "computational" in report["evidence_classes"]
    md = render_markdown(report)
    assert "not established conclusions" in md
    assert "Research Report" in md


# -- HPC workload submission ------------------------------------------------------


def test_hpc_workload_budget_and_submission(db, tmp_path) -> None:
    from enzyme_x.research.hpc_tasks import submit_cycle_workload

    created = _make_session(db, budget={"max_tasks": 1})
    sid = created["session_id"]
    actions = [
        {
            "kind": "generic_command",
            "command": ["python3", "-c", "print('ok')"],
            "estimated_cost_units": 1,
        }
    ]
    out = submit_cycle_workload(
        db,
        session_id=sid,
        actions=actions,
        jobs_dir=tmp_path / "jobs",
        tasks_dir=tmp_path / "tasks",
        wait=True,
    )
    assert out["submitted"][0]["status"] == "completed"
    # Budget exhausted (1 task consumed of 1): next submission refused.
    with pytest.raises(DataValidationError):
        submit_cycle_workload(
            db,
            session_id=sid,
            actions=actions,
            jobs_dir=tmp_path / "jobs",
            tasks_dir=tmp_path / "tasks",
            wait=True,
        )


# -- CLI + API surface ------------------------------------------------------------


def test_cli_sprint6_surface() -> None:
    runner = CliRunner()
    for args in (
        ["active-learning", "benchmark", "--help"],
        ["active-learning", "compare", "--help"],
        ["active-learning", "explain", "--help"],
        ["research", "loop", "--help"],
        ["research", "gaps", "--help"],
        ["research", "iterations", "--help"],
    ):
        result = runner.invoke(cli_app, args)
        assert result.exit_code == 0, (args, result.output)


def test_api_sprint6_endpoints(session_factory, settings, tmp_path) -> None:
    client = TestClient(create_app(session_factory=session_factory))
    strategies = client.get("/api/v1/active-learning/strategies")
    assert strategies.status_code == 200
    keys = {s["key"] for s in strategies.json()["strategies"]}
    assert {"expected_improvement", "cost_aware", "pareto", "random"} <= keys

    benchmarks = client.get("/api/v1/active-learning/benchmarks")
    assert benchmarks.status_code == 200 and benchmarks.json()["items"] == []

    gaps = client.get("/api/v1/research/gaps")
    assert gaps.status_code == 200
    iterations = client.get("/api/v1/research/iterations")
    assert iterations.status_code == 200
    tasks = client.get("/api/v1/research/tasks")
    assert tasks.status_code == 200
    comparisons = client.get("/api/v1/research/comparisons")
    assert comparisons.status_code == 200

    missing = client.post(
        "/api/v1/research/comparisons",
        json={"iteration_a_id": "nope", "iteration_b_id": "also-nope"},
    )
    assert missing.status_code in {400, 404, 422}
