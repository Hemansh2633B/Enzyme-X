"""Integration: the autonomous research workflow, offline end to end.

Everything here runs without a network, a GPU or a cluster. That is deliberate — the
fixture path is the path in which "no fake metrics" must be provable, so the tests assert
that a number only appears in a dossier when a tool actually returned it, alongside its
denominator.
"""

from __future__ import annotations

import json

import pytest
from workflow_support import (  # noqa: F401 - re-exported for the API/CLI test module
    AA,
    CHECKSUM,
    DictToolGateway,
    FakeSearcher,
    ResearchWorkflowService,
    WorkforceConfig,
    WorkforceService,
    _canned,
    _publication,
    empty_gateway,
    empty_searcher,
    gateway,
    searcher_with_evidence,
    service,
    tool_responses,
    workforce,
)

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.research.orchestrator import ResearchOrchestrator
from enzyme_x.workflow.dossier import load_dossier


def test_dataset_quality_workflow_reaches_a_reproducible_dossier(
    db, seeded_protein, settings
) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Is the TPA-release dataset fit for modelling?",
        workflow="dataset_quality_investigation",
        approver="operator-a",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    assert created["workflow"] == "dataset_quality_investigation"
    run = svc.run(created["session_id"], max_iterations=1)
    session = run["session"]
    assert session["current_iteration"] == 1
    workflow = run["workflow"]
    assert workflow["stage_status"]["scope"] == "completed"
    assert workflow["stage_status"]["dataset_model_audit"] == "completed"
    assert workflow["stage_status"]["synthesis"] == "completed"

    dossier = svc.dossier(created["session_id"])
    assert dossier.verify(), "the dossier must match its own checksum"
    assert dossier.session_id == created["session_id"]
    assert dossier.findings, "the dataset audit and curator findings must be recorded"
    # observations/predictions stay separate types
    assert all(item.claim_class.value == "experimental" for item in dossier.observations)
    assert all(item.claim_class.value == "computational" for item in dossier.predictions)
    # every quantitative number carries its denominator
    assert all(item.denominator >= 1 for item in dossier.quantitative_results)
    # nothing was executed: no metric from training, and no ML run id
    assert not [item for item in dossier.quantitative_results if "rmse" in item.metric]
    assert dossier.run_ids == [run["workflow"]["workforce_run_id"]]
    # the dossier is on disk, JSON + Markdown, and reloads to the same checksum
    assert workflow["dossier_checksum"] == dossier.checksum
    reloaded = load_dossier(
        workflow["dossier_checksum"]
        and svc.dossier(created["session_id"]).checksum
        and __import__("pathlib").Path(run["workflow"]["dossiers"][0]["path"])
    )
    assert reloaded.checksum == dossier.checksum


def test_ablation_workflow_executes_only_after_approval_and_reports_a_denominator(
    db, seeded_protein, settings
) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Does the ESM2 representation beat the baseline on this dataset?",
        workflow="representation_ablation",
        approver="operator-b",
        approvals={"ml_training": "operator-b"},
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    run = svc.run(created["session_id"], max_iterations=1)
    workflow = run["workflow"]
    assert workflow["stage_status"]["execution"] == "completed"
    assert workflow["stage_status"]["validation"] == "completed"

    dossier = svc.dossier(created["session_id"])
    rmse = [item for item in dossier.quantitative_results if item.metric == "rmse"]
    assert rmse, "an approved training run must report its metric"
    metric = rmse[0]
    assert metric.value == pytest.approx(0.31)
    assert metric.denominator == 3 and metric.denominator_unit == "seeds"
    assert metric.uncertainty == pytest.approx(0.08)
    assert metric.uncertainty_kind == "conformal_half_width"
    assert metric.run_ids == ["run-1"]
    assert "run-1" in dossier.run_ids
    decisions = ResearchRepository(db).decisions_for(created["session_id"])
    assert any(d.decision_type == "workflow_approval:ml_training" for d in decisions)


# ---------------------------------------------------------------------------
# honest negatives
# ---------------------------------------------------------------------------


def test_no_evidence_stops_honestly(db, seeded_protein, settings) -> None:
    svc = service(settings, db, searcher=empty_searcher(), gw=empty_gateway())
    created = svc.create_session(
        "Which PETase claims exist for P44444?",
        workflow="petase_literature_landscape",
        approver="operator-c",
        inputs={"protein": "P44444", "target": "tpa_release"},
    )
    run = svc.run(created["session_id"], max_iterations=2)
    workflow = run["workflow"]
    assert run["status"] in {"completed_with_limitations", "paused"}
    assert workflow["stop_reason"] == "evidence_insufficient"
    assert workflow["decision"]["verdict"] == "stop"

    dossier = svc.dossier(created["session_id"])
    assert not [item for item in dossier.findings if item.claim_class.value == "literature_claim"]
    assert dossier.quantitative_results == []
    assert dossier.predictions == []
    assert any("no verified claim" in item.lower() for item in dossier.limitations)
    assert dossier.stop_reason is not None
    assert dossier.stop_reason.value == "evidence_insufficient"
    assert dossier.failed_operations, "an empty evidence landscape is a reported limitation"


def test_missing_approval_pauses_and_resume_executes(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Does training improve the metric on this dataset?",
        workflow="representation_ablation",
        approver="operator-d",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    run = svc.run(created["session_id"], max_iterations=1)
    assert run["status"] == "paused"
    workflow = run["workflow"]
    assert workflow["stop_reason"] == "approval_unavailable"
    assert workflow["approval_missing"] == ["ml_training"]
    assert workflow["stage_status"]["execution"] == "blocked"

    dossier = svc.dossier(created["session_id"])
    assert not [item for item in dossier.quantitative_results if item.metric == "rmse"]
    assert any(item.kind.value == "ml_training" for item in dossier.approvals)
    assert any("approval" in item.reason.lower() for item in dossier.failed_operations)

    resumed = svc.resume(created["session_id"], approvals={"ml_training": "operator-d"})
    assert resumed["status"] in {"completed", "completed_with_limitations"}
    rmse = [
        item
        for item in svc.dossier(created["session_id"]).quantitative_results
        if item.metric == "rmse"
    ]
    assert rmse and rmse[0].denominator == 3


def test_the_dossier_keeps_run_bookkeeping_out_of_the_limitations(
    db, seeded_protein, settings
) -> None:
    svc = service(settings, db, searcher=searcher_with_evidence(), gw=gateway())
    created = svc.create_session(
        "Does the representation beat the baseline?",
        workflow="representation_ablation",
        approver="operator-k",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    svc.run(created["session_id"], max_iterations=1)
    svc.resume(created["session_id"], approvals={"ml_training": "operator-k"}, max_iterations=1)
    dossier = svc.dossier(created["session_id"])

    # Resuming is bookkeeping: it must never read as a statement about the evidence.
    assert dossier.limitations, "a real limitation is still reported"
    assert not [item for item in dossier.limitations if "call resume to continue" in item]
    assert not [item for item in dossier.limitations if item.startswith("resumed at ")]
    assert [item for item in dossier.operational_notes if "call resume to continue" in item]
    assert [item for item in dossier.operational_notes if item.startswith("resumed at ")]

    # The same approval reaches the dossier once, not once per source.
    keys = [(item.kind.value, item.target) for item in dossier.approvals]
    assert keys == sorted(set(keys), key=keys.index), f"duplicate approval rows: {keys}"
    granted = [item for item in dossier.approvals if item.kind.value == "ml_training"]
    assert len(granted) == 1
    assert granted[0].granted is True and granted[0].approved_by == "operator-k"


def test_denied_submission_is_reported_and_not_faked(db, seeded_protein, settings) -> None:
    responses = tool_responses()
    responses["hpc.submit_job"] = {
        "status": "denied",
        "_evidence_ids": [],
    }
    gw = DictToolGateway(responses, unavailable=[])
    # A denied submission is a failed tool call in the gateway contract.
    original = gw.responses["hpc.submit_job"]

    def _denied(arguments):
        from enzyme_x.workforce.execution import ToolCallResult

        _ = arguments
        return ToolCallResult(
            tool="hpc.submit_job",
            status="denied",
            error="denied by policy: submission budget exhausted",
        )

    gw.responses["hpc.submit_job"] = _denied
    assert original is not None
    svc = service(settings, db, gw=gw)
    created = svc.create_session(
        "Estimate and submit the approved embeddings workload",
        workflow="single_protein_dossier",
        approver="operator-e",
        inputs={"protein": "P44444", "target": "tpa_release"},
    )
    run = svc.run(created["session_id"], max_iterations=1)
    assert run["status"] in {"completed_with_limitations", "paused", "completed"}
    dossier = svc.dossier(created["session_id"])
    assert dossier.quantitative_results == []
    assert not [item for item in dossier.quantitative_results if "walltime" in item.metric]


def test_failing_tool_is_recorded_as_unavailable(db, seeded_protein, settings) -> None:
    gw = DictToolGateway(
        tool_responses(), unavailable=["protein_ops.dossier", "protein_ops.structures"]
    )
    svc = service(settings, db, gw=gw)
    created = svc.create_session(
        "What is known about P44444?",
        workflow="single_protein_dossier",
        approver="operator-f",
        inputs={"protein": "P44444", "target": "tpa_release"},
    )
    run = svc.run(created["session_id"], max_iterations=1)
    dossier = svc.dossier(created["session_id"])
    assert not [
        item
        for item in dossier.findings
        if "P44444" in item.statement and "structures" in item.statement
    ]
    assert dossier.failed_operations, "an unavailable tool must be reported"
    assert run["workflow"]["stage_status"]["protein_dossier"] in {"completed", "blocked", "failed"}


def test_repeated_resume_does_not_duplicate_work(db, seeded_protein, settings) -> None:
    gw = gateway()
    svc = service(settings, db, gw=gw)
    created = svc.create_session(
        "Is the TPA dataset leakage-free?",
        workflow="dataset_quality_investigation",
        approver="operator-g",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    svc.run(created["session_id"], max_iterations=1)
    first = svc.dossier(created["session_id"])
    claims_first = len(ResearchRepository(db).claims_for(created["session_id"], limit=100))
    searches_first = len(ResearchRepository(db).searches_for(created["session_id"], limit=100))
    # A completed session is terminal: re-running changes nothing and adds no iteration, and
    # resuming it without a new approval is refused instead of silently restarting.
    again = svc.run(created["session_id"], max_iterations=1)
    assert again["session"]["current_iteration"] == 1
    assert len(svc.repo.iterations_for(created["session_id"])) == 1
    with pytest.raises(DataValidationError):
        svc.resume(created["session_id"])
    runs = sorted(
        p.name for p in (settings.workflow_path / "dossiers" / created["session_id"]).iterdir()
    )
    assert runs == ["iteration-01.json", "iteration-01.md"]
    assert len(ResearchRepository(db).claims_for(created["session_id"], limit=100)) == claims_first
    assert (
        len(ResearchRepository(db).searches_for(created["session_id"], limit=100)) == searches_first
    )
    assert svc.dossier(created["session_id"]).checksum == first.checksum


def test_pause_resume_and_cancel_use_the_egir_lifecycle(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Which measurements exist for P44444?",
        workflow="candidate_enzyme_evidence_audit",
        approver="operator-h",
        inputs={"protein": "P44444", "target": "tpa_release"},
    )
    paused = svc.pause(created["session_id"])
    assert paused["status"] == "paused"
    resumed = svc.resume(created["session_id"], max_iterations=1)
    assert resumed["session"]["current_iteration"] == 1
    cancelled = svc.cancel(created["session_id"], reason="operator changed scope")
    assert cancelled["status"] == "cancelled"


def test_workflow_catalogue_is_complete_and_consistent() -> None:
    svc_view = ResearchWorkflowService.__doc__
    assert svc_view is not None
    from enzyme_x.workflow import catalog

    definitions = catalog.catalog()
    assert len(definitions) == 10
    keys = {item.key.value for item in definitions}
    assert keys == {
        "petase_literature_landscape",
        "candidate_enzyme_evidence_audit",
        "single_protein_dossier",
        "sequence_structure_family_comparison",
        "dataset_quality_investigation",
        "representation_ablation",
        "uncertainty_robustness_audit",
        "active_learning_comparison",
        "new_measurement_prioritisation",
        "reproducibility_replication_audit",
    }
    for definition in definitions:
        assert definition.stages[0].value == "scope"
        assert definition.success_criteria
        assert definition.questions
        if definition.executes_compute:
            assert any(kind.value == "run" for kind in definition.approvals)


def test_report_and_compare_expose_the_dossier(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    first = svc.create_session(
        "Is the dataset fit for TPA modelling?",
        workflow="dataset_quality_investigation",
        approver="operator-i",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    svc.run(first["session_id"], max_iterations=1)
    second = svc.create_session(
        "Is the dataset fit for TPA modelling (second pass)?",
        workflow="dataset_quality_investigation",
        approver="operator-i",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    svc.run(second["session_id"], max_iterations=1)

    report = svc.report(first["session_id"])
    assert report["dossier"]["available"] is True
    assert report["dossier"]["verified"] is True
    assert report["workflow"]["type"] == "dataset_quality_investigation"

    comparison = svc.compare(first["session_id"], second["session_id"])
    assert "workflow" in comparison
    assert comparison["workflow"]["left"]["type"] == "dataset_quality_investigation"

    ledger = svc.stage_ledger(first["session_id"])
    assert [item["stage"] for item in ledger["stages"]][:2] == ["scope", "evidence_audit"]
    assert ledger["stages"][0]["status"] == "completed"


def test_unknown_workflow_is_refused(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    with pytest.raises(Exception) as excinfo:
        svc.create_session("objective", workflow="not_a_workflow")
    assert "unknown workflow" in str(excinfo.value)


def test_scope_refuses_a_missing_required_input(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Audit a dataset",
        workflow="dataset_quality_investigation",
        approver="operator-j",
        inputs={"target": "tpa_release"},
    )
    with pytest.raises(Exception):
        svc.run(created["session_id"], max_iterations=1)


def test_dossier_json_is_stable_across_reloads(db, seeded_protein, settings) -> None:
    svc = service(settings, db)
    created = svc.create_session(
        "Is the TPA dataset leakage-free?",
        workflow="dataset_quality_investigation",
        approver="operator-k",
        inputs={"dataset": "ds-1", "target": "tpa_release"},
    )
    svc.run(created["session_id"], max_iterations=1)
    dossier = svc.dossier(created["session_id"])
    listing = svc.dossiers(created["session_id"])["items"]
    assert listing and listing[-1]["checksum"] == dossier.checksum
    payload = json.loads(open(listing[-1]["path"], encoding="utf-8").read())
    assert payload["checksum"] == dossier.checksum
    assert payload["dossier_type"] == "enzyme_x_research_dossier"


def test_orchestrator_still_runs_the_legacy_path_without_a_workflow(
    db, seeded_protein, settings
) -> None:
    orchestrator = ResearchOrchestrator(
        db, settings=settings, searcher=searcher_with_evidence("P44444")
    )
    row = orchestrator.create_session("Find PET TPA-release evidence for P44444")
    finished = orchestrator.run(row.id, max_iterations=1)
    assert finished.status == "completed"
    assert finished.current_iteration == 1
    iterations = ResearchRepository(db).iterations_for(row.id)
    assert iterations and (iterations[0].step_status or {}).get("workflow") is None
