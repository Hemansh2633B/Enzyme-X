"""Ablation: paired comparison, and the conditions under which no winner may be declared."""

from __future__ import annotations

import pytest

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.ablation import AblationRunner, ablation_request, summarise_ablation
from enzyme_x.evaluation.contracts import (
    SystemConfig,
    SystemOutput,
)
from enzyme_x.evaluation.runner import EvaluationRunner
from enzyme_x.evaluation.semantics import ReviewStatus, SystemKind
from enzyme_x.evaluation.suite import LoadedSuite, load_suite
from enzyme_x.evaluation.systems import CallableSystem, EvalContext


def _signed(loaded: LoadedSuite) -> LoadedSuite:
    payload = loaded.suite.model_dump(mode="json")
    payload["review"]["status"] = "reviewed"
    for task in payload["tasks"]:
        task["review"] = [
            {
                "reviewer": "dr-a",
                "role": "curator",
                "reviewed_at": "2026-12-27T12:00:00Z",
                "blinded": True,
                "rubric_version": "1.0.0",
                "rationale": "reference matches the fixture",
            }
        ]
    from enzyme_x.evaluation.suite import parse_suite

    suite = parse_suite(payload)
    return LoadedSuite(suite=suite, source="test:signed", digest=suite.digest())


def _oracle(reference_system):  # type: ignore[no-untyped-def]
    def run(task, context: EvalContext) -> SystemOutput:
        return reference_system(task)

    return CallableSystem(SystemConfig(id="oracle", kind=SystemKind.HARNESS, engine="oracle"), run)


def _weak(reference_system):  # type: ignore[no-untyped-def]
    def run(task, context: EvalContext) -> SystemOutput:
        # Answers nothing at all: a floor for what "no capability" looks like.
        return SystemOutput(task_id=task.id)

    return CallableSystem(SystemConfig(id="weak", kind=SystemKind.HARNESS, engine="weak"), run)


@pytest.fixture()
def signed_loaded():  # type: ignore[no-untyped-def]
    return _signed(load_suite())


def test_ablation_ranks_only_when_the_difference_is_real(
    signed_loaded, reference_system, tmp_path
) -> None:
    oracle = _oracle(reference_system)
    weak = _weak(reference_system)
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request(
        signed_loaded.version,
        [oracle.config, weak.config],
        bootstrap_iterations=200,
        seed=0,
    )
    outcome = AblationRunner(signed_loaded, runner=runner).run(
        request, systems={"oracle": oracle, "weak": weak}
    )
    result = outcome.result
    assert result.ranking == ["oracle", "weak"]
    assert result.best == "oracle"
    assert result.verdict.value == "pass"
    assert {comparison.metric.value for comparison in result.comparisons} >= {
        "task_completion",
        "claim_recall",
    }
    assert all(comparison.n_pairs == 21 for comparison in result.comparisons)
    assert set(outcome.runs) == {"oracle", "weak"}
    assert all(
        record.manifest.suite_digest == signed_loaded.digest for record in outcome.runs.values()
    )


def test_unsigned_suite_withholds_the_ranking(reference_system, tmp_path) -> None:
    loaded = load_suite()
    oracle = _oracle(reference_system)
    weak = _weak(reference_system)
    runner = EvaluationRunner(loaded, workspace=tmp_path / "ws")
    request = ablation_request(
        loaded.version, [oracle.config, weak.config], bootstrap_iterations=100, seed=0
    )
    result = (
        AblationRunner(loaded, runner=runner)
        .run(request, systems={"oracle": oracle, "weak": weak})
        .result
    )
    assert result.comparisons == []
    assert result.ranking == []
    assert result.best is None
    assert result.verdict.value == "inconclusive"
    assert any("not human-reviewed" in line for line in result.disclosure)
    assert result.skipped.get("ranking") == "suite not reviewed"


def test_too_few_tasks_is_refused(signed_loaded, reference_system, tmp_path) -> None:
    oracle = _oracle(reference_system)
    weak = _weak(reference_system)
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request(
        signed_loaded.version,
        [oracle.config, weak.config],
        task_ids=["cite-span-01", "lit-version-01"],
        min_tasks_per_system=5,
        bootstrap_iterations=50,
    )
    result = (
        AblationRunner(signed_loaded, runner=runner)
        .run(request, systems={"oracle": oracle, "weak": weak})
        .result
    )
    assert result.ranking == []
    assert result.skipped.get("all") == "too few tasks"
    assert any("below the requested minimum" in line for line in result.disclosure)


def test_request_needs_two_systems(signed_loaded, reference_system, tmp_path) -> None:
    oracle = _oracle(reference_system)
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request(signed_loaded.version, [oracle.config])
    with pytest.raises(DataValidationError):
        AblationRunner(signed_loaded, runner=runner).run(request, systems={"oracle": oracle})


def test_suite_version_mismatch_is_refused(signed_loaded, reference_system, tmp_path) -> None:
    oracle = _oracle(reference_system)
    weak = _weak(reference_system)
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request("0.9.9", [oracle.config, weak.config], bootstrap_iterations=50)
    result = (
        AblationRunner(signed_loaded, runner=runner)
        .run(request, systems={"oracle": oracle, "weak": weak})
        .result
    )
    assert result.ranking == []
    assert result.skipped.get("all") == "suite version mismatch"
    assert any("suite version" in line for line in result.disclosure)


def test_runner_config_must_match_the_request(signed_loaded, reference_system, tmp_path) -> None:
    oracle = _oracle(reference_system)
    mismatched = CallableSystem(
        SystemConfig(id="weak", kind=SystemKind.HARNESS, engine="something-else"),
        lambda task, context: SystemOutput(task_id=task.id),
    )
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request(signed_loaded.version, [oracle.config, mismatched.config])
    with pytest.raises(DataValidationError):
        AblationRunner(signed_loaded, runner=runner).run(
            request,
            systems={
                "oracle": oracle,
                "weak": CallableSystem(
                    SystemConfig(id="weak", kind=SystemKind.HARNESS, engine="weak"),
                    lambda task, context: SystemOutput(task_id=task.id),
                ),
            },
        )


def test_summary_carries_disclosure(signed_loaded, reference_system, tmp_path) -> None:
    oracle = _oracle(reference_system)
    weak = _weak(reference_system)
    runner = EvaluationRunner(signed_loaded, workspace=tmp_path / "ws")
    request = ablation_request(
        signed_loaded.version, [oracle.config, weak.config], bootstrap_iterations=100
    )
    outcome = AblationRunner(signed_loaded, runner=runner).run(
        request, systems={"oracle": oracle, "weak": weak}
    )
    summary = summarise_ablation(outcome.result)
    assert summary["best"] == "oracle"
    assert summary["verdict"] == "pass"
    assert summary["significant"]
    assert outcome.result.runs["oracle"].suite_version == signed_loaded.version
    assert signed_loaded.suite.review.status is ReviewStatus.REVIEWED
