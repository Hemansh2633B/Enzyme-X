"""Milestone 9: delegation and parallel-safety rules.

A subagent exists only when its task is independently useful and has a declared schema. Work
runs in parallel only when it does not write the same state and does not compete for a
constrained resource. These tests pin both rules down: dependencies are respected, conflicts
are serialised, and a supervisor that *insists* on running a conflicting pair in parallel is
refused rather than quietly interleaved.
"""

from __future__ import annotations

import pytest

from enzyme_x.workforce.contracts import SupervisorPlan
from enzyme_x.workforce.delegation import (
    DelegationConflict,
    conflicts,
    delegation,
    plan_parallel_groups,
    validate_plan,
)
from enzyme_x.workforce.semantics import (
    DelegationRefusedError,
    ParallelConflictError,
    WorkforceRole,
)


def _lit() -> object:
    return delegation(
        WorkforceRole.LITERATURE,
        task_id="t1",
        question="what is known?",
        purpose="map the cited literature",
    )


def _evidence() -> object:
    return delegation(
        WorkforceRole.EVIDENCE,
        task_id="t2",
        question="which measurements hold up?",
        purpose="check provenance and units",
        depends_on=["t1"],
    )


def test_a_dependency_is_placed_in_a_later_group() -> None:
    plan = plan_parallel_groups([_evidence(), _lit()])  # type: ignore[list-item]
    assert plan.groups == [["t1"], ["t2"]]
    assert plan.max_parallel == 1


def test_independent_tasks_share_a_group() -> None:
    protein = delegation(
        WorkforceRole.PROTEIN,
        task_id="t3",
        question="what structures exist?",
        purpose="build a dossier",
    )
    dataset = delegation(
        WorkforceRole.DATASET,
        task_id="t4",
        question="is the dataset clean?",
        purpose="audit coverage and leakage",
    )
    plan = plan_parallel_groups([_lit(), protein, dataset])  # type: ignore[list-item]
    assert plan.groups == [["t1", "t3", "t4"]]
    assert plan.max_parallel == 3


def test_two_writers_of_the_same_state_are_serialised() -> None:
    first = delegation(
        WorkforceRole.EVIDENCE,
        task_id="a",
        question="q",
        purpose="p",
        produces=["evidence_review"],
    )
    second = delegation(
        WorkforceRole.EVIDENCE,
        task_id="b",
        question="q",
        purpose="p",
        produces=["evidence_review"],
    )
    assert conflicts(first, second)[0].reason.startswith("both tasks write")
    plan = plan_parallel_groups([first, second])
    assert plan.groups == [["a"], ["b"]]
    assert plan.serialised and "write the same state keys" in plan.serialised[0]


def test_insisting_on_parallel_mutation_is_refused() -> None:
    first = delegation(
        WorkforceRole.HPC, task_id="h1", question="q", purpose="p", parallel_safe=True
    )
    second = delegation(
        WorkforceRole.HPC, task_id="h2", question="q", purpose="p", parallel_safe=True
    )
    with pytest.raises(ParallelConflictError):
        plan_parallel_groups([first, second])


def test_constrained_resources_are_named_in_the_conflict() -> None:
    ml_one = delegation(WorkforceRole.ML, task_id="m1", question="q", purpose="p")
    ml_two = delegation(WorkforceRole.ML, task_id="m2", question="q", purpose="p")
    found = conflicts(ml_one, ml_two)
    assert any("gpu_hours" in item.shared for item in found)


def test_a_dependency_on_a_task_that_was_never_delegated_is_refused() -> None:
    orphan = delegation(
        WorkforceRole.EVIDENCE,
        task_id="t2",
        question="q",
        purpose="p",
        depends_on=["t1"],
    )
    with pytest.raises(DelegationRefusedError):
        plan_parallel_groups([orphan])


def test_a_cycle_is_refused() -> None:
    first = delegation(
        WorkforceRole.EVIDENCE, task_id="a", question="q", purpose="p", depends_on=["b"]
    )
    second = delegation(
        WorkforceRole.DATASET, task_id="b", question="q", purpose="p", depends_on=["a"]
    )
    with pytest.raises(DelegationRefusedError):
        plan_parallel_groups([first, second])


def test_a_plan_without_an_auditor_cannot_run() -> None:
    plan = SupervisorPlan(
        run_id="wf-1",
        objective="objective",
        delegations=[_lit()],  # type: ignore[list-item]
    )
    with pytest.raises(DelegationRefusedError):
        validate_plan(plan)


def test_the_supervisor_may_not_delegate_to_itself() -> None:
    supervisor = delegation(
        WorkforceRole.SUPERVISOR,
        task_id="t0",
        question="objective",
        purpose="do everything alone",
    )
    auditor = delegation(
        WorkforceRole.AUDITOR,
        task_id="t9",
        question="audit",
        purpose="critique",
    )
    plan = SupervisorPlan(
        run_id="wf-2",
        objective="objective",
        delegations=[supervisor, auditor],
    )
    with pytest.raises(DelegationRefusedError):
        validate_plan(plan)


def test_a_plan_with_only_an_auditor_is_refused() -> None:
    auditor = delegation(WorkforceRole.AUDITOR, task_id="t9", question="audit", purpose="critique")
    with pytest.raises(DelegationRefusedError):
        validate_plan(SupervisorPlan(run_id="wf-4", objective="o", delegations=[auditor]))


def test_an_empty_plan_is_refused() -> None:
    with pytest.raises(DelegationRefusedError):
        validate_plan(SupervisorPlan(run_id="wf-3", objective="objective", delegations=[]))


def test_conflict_models_are_serialisable() -> None:
    conflict = DelegationConflict(left="a", right="b", reason="r", shared=["x"])
    assert conflict.model_dump()["shared"] == ["x"]
