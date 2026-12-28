"""Unit: the workflow primitives — budgets, progress, the decision table, the dossier.

These are the pieces that decide when a session stops and what a dossier may claim, so the
tests check the refusals as carefully as the successes.
"""

from __future__ import annotations

import pytest

from enzyme_x.config import Settings
from enzyme_x.workflow import catalog
from enzyme_x.workflow.budget import BudgetRefusedError, BudgetTracker, budget_from_settings
from enzyme_x.workflow.contracts import (
    DiscoveryReport,
    Dossier,
    FalsifiableQuestion,
    Finding,
    IterationBudget,
    ProgressRecord,
    QuantitativeResult,
    Scope,
    StopCriteria,
    SuccessCriterion,
    VerificationReport,
)
from enzyme_x.workflow.progress import (
    classify_progress,
    decide,
    detect_plateau,
    duplicate_queries,
    next_task,
)
from enzyme_x.workflow.semantics import (
    ClaimClass,
    IterationVerdict,
    ProtectedConstraintError,
    StopReason,
    WorkflowStage,
    WorkflowType,
)


def test_budget_never_exceeds_the_configured_cap() -> None:
    settings = Settings(environment="test")
    budget = budget_from_settings(settings)
    assert budget.searches == settings.workflow_max_searches_per_iteration
    assert budget.hpc_jobs == settings.workflow_max_hpc_jobs_per_iteration == 0
    assert budget.tokens == 0, "tokens are only allowed when an LLM is enabled"

    # An EGIR session allowance may lower the cap but never raise it.
    lowered = budget_from_settings(settings, session_budgets={"max_searches_per_iteration": 2})
    assert lowered.searches == 2
    raised = budget_from_settings(settings, session_budgets={"max_searches_per_iteration": 99})
    assert raised.searches == settings.workflow_max_searches_per_iteration

    # A per-session override may only narrow the allowance.
    narrower = budget_from_settings(settings, overrides={"searches": 1, "tool_calls": 3})
    assert (narrower.searches, narrower.tool_calls) == (1, 3)

    with pytest.raises(ProtectedConstraintError):
        budget_from_settings(settings, overrides={"searches": 99})
    with pytest.raises(ProtectedConstraintError):
        budget_from_settings(settings, overrides={"searches": -1})
    with pytest.raises(ProtectedConstraintError):
        budget_from_settings(settings, overrides={"gpus": 4})
    with pytest.raises(ProtectedConstraintError):
        budget_from_settings(settings, overrides={"searches": "many"})


def test_budget_tracker_refuses_an_overdraft_and_reports_what_is_left() -> None:
    budget = IterationBudget(searches=1, tool_calls=2, wall_time_seconds=60)
    tracker = BudgetTracker(budget, clock=lambda: 0.0)
    tracker.charge(searches=1)
    tracker.charge(tool_calls=2)
    exhausted = tracker.exhausted()
    assert {"searches", "tool_calls"} <= set(exhausted)
    assert tracker.remaining()["searches"] == 0
    with pytest.raises(BudgetRefusedError):
        tracker.charge(searches=1)
    error = tracker.exhausted_error()
    assert "searches" in str(error)
    snapshot = tracker.snapshot()
    assert snapshot["budget"]["searches"] == 1
    assert snapshot["exhausted"] == exhausted


def test_progress_classification_separates_documentation_from_science() -> None:
    documentation = classify_progress(iteration=1, dossier_written=True)
    assert documentation.documentation == 1
    assert documentation.scientifically_progressive is False
    assert "plateau" in documentation.note

    evidence = classify_progress(
        iteration=2,
        verification=VerificationReport(verified_claim_ids=["claim-1"]),
        discovery=DiscoveryReport(searches_run=1, new_publications=1),
        dossier_written=True,
    )
    assert evidence.research_progress == 1
    assert evidence.scientifically_progressive is True
    assert evidence.documentation == 0

    data = classify_progress(iteration=3, applied_experiment_ids=["exp-1"])
    assert data.new_data == 1
    model = classify_progress(
        iteration=4, scorecard={"prediction_quality": "improved", "uncertainty": "reduced"}
    )
    assert model.model_improvement == 2


def test_duplicate_search_detection_is_normalised() -> None:
    outcome = duplicate_queries(
        ["PETase   TPA release", "petase kinetics"], already=["petase tpa release"]
    )
    assert outcome["duplicated"] == ["PETase   TPA release"]
    assert outcome["fresh"] == ["petase kinetics"]
    assert outcome["all_duplicated"] is False

    everything = duplicate_queries(["petase"], already=["PETase", "petase"])
    assert everything["all_duplicated"] is True
    assert duplicate_queries([], already=["petase"])["all_duplicated"] is False


def _record(iteration: int, *, progress: bool) -> ProgressRecord:
    return classify_progress(
        iteration=iteration,
        verification=VerificationReport(verified_claim_ids=["claim-1"] if progress else []),
        dossier_written=True,
    )


def test_plateau_needs_consecutive_iterations_without_scientific_progress() -> None:
    history = [_record(1, progress=True), _record(2, progress=False)]
    assert detect_plateau(history, window=2)["plateau"] is False
    history.append(_record(3, progress=False))
    plateau = detect_plateau(history, window=2)
    assert plateau["plateau"] is True
    assert plateau["consecutive_without_progress"] == 2


def _scope(**updates) -> Scope:
    payload = {
        "objective": "Which PETase measurements are supported by a citable source?",
        "workflow": WorkflowType.PETASE_LITERATURE_LANDSCAPE,
        "stop_criteria": StopCriteria(
            max_iterations=3,
            max_consecutive_plateau=2,
            stop_without_new_evidence_rounds=2,
            stop_on_repeated_failures=2,
            min_verified_evidence=1,
        ),
        "falsifiable_questions": [
            FalsifiableQuestion(
                question="Which measurements exist?",
                falsified_if="no citable measurement is found",
            )
        ],
        "success_criteria": [
            SuccessCriterion(
                key="cited",
                statement="every finding carries a citation",
                measurable_by="verified claim count",
            )
        ],
    }
    payload.update(updates)
    return Scope(**payload)


def test_the_stop_precedence_is_declared_and_ordered() -> None:
    quiet = _record(1, progress=False)
    base = {
        "scope": _scope(),
        "progress": quiet,
        "history": [quiet],
    }

    def reason(**kwargs) -> StopReason | None:
        return decide(**{**base, **kwargs}).reason

    assert reason() is None, "one quiet iteration is not yet a plateau"
    assert reason(budget_exhausted=["searches"]) is StopReason.BUDGET_EXHAUSTED
    assert (
        reason(budget_exhausted=["searches"], approval_missing=True) is StopReason.BUDGET_EXHAUSTED
    ), "an exhausted budget outranks a missing approval"
    assert (
        reason(approval_missing=True, evidence_insufficient=True) is StopReason.APPROVAL_UNAVAILABLE
    )
    assert reason(evidence_insufficient=True, searches_all_duplicated=True) is (
        StopReason.EVIDENCE_INSUFFICIENT
    )
    assert reason(searches_all_duplicated=True) is StopReason.DUPLICATED_SEARCHES
    assert reason(stage_failures={"synthesis": 2}) is StopReason.REPEATED_FAILURES
    assert reason(stage_failures={"synthesis": 1}) is None
    assert reason(history=[quiet, _record(2, progress=False)]) is StopReason.PROGRESS_PLATEAU
    assert reason(success_satisfied=True) is StopReason.OBJECTIVE_SATISFIED
    assert (
        reason(
            history=[
                _record(1, progress=True),
                _record(2, progress=True),
                _record(3, progress=False),
            ],
            iteration=3,
            current_iteration=3,
        )
        is StopReason.MAX_ITERATIONS
    )


def test_no_decision_ever_relaxes_a_stop_criterion() -> None:
    """However good the scorecard looks, a protected constraint cannot be waived by decide()."""

    quiet = _record(1, progress=False)
    decision = decide(
        scope=_scope(),
        progress=quiet,
        history=[quiet],
        budget_exhausted=["searches"],
        success_satisfied=True,
    )
    assert decision.verdict is IterationVerdict.STOP
    assert decision.reason is StopReason.BUDGET_EXHAUSTED
    # `success_satisfied` changes nothing: the budget stop is not negotiable.
    assert "budget" in decision.rationale.lower()


def test_next_task_moves_forward_and_cannot_spin() -> None:
    scope = _scope()
    question, queries = next_task(scope, searched_queries=[])
    assert question == "Which measurements exist?"
    assert queries, "a fresh question yields a query to run"

    question, queries = next_task(scope, searched_queries=queries)
    assert question == "Which measurements exist?"
    assert queries == [], "an already-searched question yields no query, so the loop stops"


def test_dossier_seals_and_refuses_a_tampered_body() -> None:
    dossier = Dossier(
        dossier_id="dossier-test-01",
        session_id="session-1",
        iteration=1,
        workflow=WorkflowType.DATASET_QUALITY_INVESTIGATION,
        objective="Is this dataset fit for the declared endpoint?",
        scope=_scope(),
        findings=[
            Finding(
                claim_class=ClaimClass.DATABASE,
                statement="the dataset has 42 mapped rows",
                evidence_ids=["ds-1"],
            )
        ],
        quantitative_results=[
            QuantitativeResult(
                metric="rmse",
                value=0.31,
                unit="log10_mM",
                denominator=3,
                denominator_unit="seeds",
                uncertainty=0.08,
                uncertainty_kind="std",
                basis="measured",
            )
        ],
    ).seal()
    assert dossier.verify() is True
    tampered = dossier.model_copy(update={"objective": "a different objective"})
    assert tampered.verify() is False
    re_sealed = tampered.seal()
    assert re_sealed.verify() is True
    assert re_sealed.checksum != dossier.checksum
    assert dossier.operational_notes == [], "bookkeeping only appears when a run was resumed"

    # A number without an uncertainty and without a stated reason is not publishable.
    with pytest.raises(Exception):
        QuantitativeResult(
            metric="rmse", value=0.31, unit="log10_mM", denominator=3, denominator_unit="seeds"
        )
    explained = QuantitativeResult(
        metric="rmse",
        value=0.31,
        unit="log10_mM",
        denominator=3,
        denominator_unit="seeds",
        uncertainty_absent_reason="a single seed was trained; no spread exists",
    )
    assert explained.uncertainty is None
    assert explained.denominator == 3


def test_catalogue_is_complete_and_consistent() -> None:
    definitions = catalog.catalog()
    assert len(definitions) == 10
    keys = {item.key for item in definitions}
    assert keys == set(WorkflowType)
    for definition in definitions:
        assert definition.stages[0] is WorkflowStage.SCOPE
        assert definition.stages[-1] is WorkflowStage.ITERATION_DECISION
        assert WorkflowStage.SYNTHESIS in definition.stages
        assert WorkflowStage.CRITIQUE in definition.stages
        if definition.executes_compute:
            assert definition.approvals, "a workflow that executes compute must ask for approval"
        assert definition.success_criteria, "every workflow declares how success is judged"
        assert definition.questions, "every workflow declares falsifiable questions"
    assert catalog.default_workflow().key is WorkflowType.PETASE_LITERATURE_LANDSCAPE
    assert catalog.is_known("single_protein_dossier") is True
    assert catalog.is_known("does_not_exist") is False
    with pytest.raises(Exception):
        catalog.definition("does_not_exist")
