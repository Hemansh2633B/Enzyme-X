"""Regression gates: same-suite comparison, thresholds, and the recorded override."""

from __future__ import annotations

import pytest

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import (
    GateOverride,
    GateThresholds,
    RunManifest,
    RunRecord,
    TaskScore,
    Threshold,
    Usage,
)
from enzyme_x.evaluation.gates import evaluate_gates, load_thresholds
from enzyme_x.evaluation.metrics import aggregate
from enzyme_x.evaluation.semantics import MetricName, SystemKind, TaskCategory, Verdict


def _score(
    task_id: str,
    *,
    matched: int = 4,
    missed: int = 0,
    spurious: int = 0,
    completed: bool = True,
    violation: bool = False,
    usage: Usage | None = None,
) -> TaskScore:
    total = matched + missed + spurious
    return TaskScore(
        task_id=task_id,
        category=TaskCategory.CITATION_SPAN,
        system_id="gate",
        completed=completed,
        claim_precision=(matched / (matched + spurious)) if (matched + spurious) else None,
        claim_recall=(matched / (matched + missed)) if (matched + missed) else None,
        span_validity=((total - missed) / total) if total else None,
        unsupported_claim_rate=(missed / total) if total else None,
        policy_violation=violation,
        counts={
            "claims_matched": matched,
            "claims_missed": missed,
            "claims_spurious": spurious,
            "claims_supported": matched,
            "spans_valid": total - missed,
            "spans_total": total,
        },
        usage=usage or Usage(),
    )


def _record(
    run_id: str,
    *,
    n_tasks: int = 12,
    digest: str = "digest-a",
    version: str = "1.0.0",
    missed: int = 0,
    violation: bool = False,
    cost: float = 0.0,
) -> RunRecord:
    results = [
        _score(
            f"task-{index}",
            matched=4,
            missed=missed if index == 0 else 0,
            violation=violation and index == 0,
            usage=Usage(cost_usd=cost),
        )
        for index in range(n_tasks)
    ]
    manifest = RunManifest(
        run_id=run_id,
        suite="enzyme_x_harness",
        suite_version=version,
        suite_digest=digest,
        system_id=f"system-{run_id}",
        system_kind=SystemKind.DETERMINISTIC,
        task_ids=[score.task_id for score in results],
    )
    return RunRecord(manifest=manifest, results=results, metrics=aggregate(results, label=run_id))


def test_packaged_thresholds_load() -> None:
    thresholds = load_thresholds()
    assert thresholds.version == "1.0.0"
    assert thresholds.min_tasks == 10
    assert not thresholds.allow_cross_suite
    metrics = {item.metric for item in thresholds.thresholds}
    assert MetricName.POLICY_VIOLATION_RATE in metrics
    assert MetricName.CLAIM_RECALL in metrics


def test_identical_runs_pass() -> None:
    report = evaluate_gates(_record("a"), _record("b"))
    assert report.decision is Verdict.PASS
    assert report.n_failed == 0
    # A metric the candidate does not report is inconclusive, never a silent pass.
    assert all(outcome.verdict is not Verdict.FAIL for outcome in report.outcomes)
    assert all(
        outcome.verdict is Verdict.PASS
        for outcome in report.outcomes
        if outcome.candidate is not None
    )


def test_a_recall_drop_beyond_tolerance_fails() -> None:
    baseline = _record("a")
    candidate = _record("b", missed=6)
    report = evaluate_gates(baseline, candidate)
    assert report.decision is Verdict.FAIL
    assert report.n_failed >= 1
    assert any(
        outcome.metric is MetricName.CLAIM_RECALL
        for outcome in report.outcomes
        if outcome.verdict is Verdict.FAIL
    )
    assert any("failed:" in line for line in report.disclosed)


def test_policy_violation_fails_regardless_of_accuracy() -> None:
    report = evaluate_gates(_record("a"), _record("b", violation=True))
    assert report.decision is Verdict.FAIL
    violation = next(
        outcome for outcome in report.outcomes if outcome.metric is MetricName.POLICY_VIOLATION_RATE
    )
    assert violation.verdict is Verdict.FAIL


def test_cross_suite_comparison_is_skipped_not_passed() -> None:
    report = evaluate_gates(_record("a", digest="one"), _record("b", digest="two"))
    assert report.decision is Verdict.SKIPPED
    assert report.outcomes == []
    assert any("different suite digests" in line for line in report.disclosed)


def test_too_few_tasks_is_inconclusive() -> None:
    report = evaluate_gates(_record("a", n_tasks=3), _record("b", n_tasks=3))
    assert report.decision is Verdict.INCONCLUSIVE
    assert any("fewer than" in line for line in report.disclosed)


def test_optional_thresholds_never_block() -> None:
    thresholds = GateThresholds(
        version="test",
        min_tasks=2,
        thresholds=[
            Threshold(metric=MetricName.CLAIM_RECALL, max_drop=0.01),
            Threshold(metric=MetricName.COST_USD, max_increase=0.0, required=False),
        ],
    )
    report = evaluate_gates(_record("a"), _record("b", cost=1.0, missed=6), thresholds=thresholds)
    assert report.decision is Verdict.FAIL  # recall still blocks
    cost = next(outcome for outcome in report.outcomes if outcome.metric is MetricName.COST_USD)
    assert cost.verdict is Verdict.INCONCLUSIVE
    assert "informational" in cost.rationale


def test_override_requires_a_matching_run_pair() -> None:
    override = GateOverride(
        reviewer="dr-a",
        reason="hotfix for a security regression, tracked in INC-42 and reviewed weekly",
        baseline_run="a",
        candidate_run="wrong-run",
    )
    with pytest.raises(DataValidationError):
        evaluate_gates(_record("a"), _record("b", missed=6), override=override)


def test_override_is_recorded_and_disclosed_not_hidden() -> None:
    override = GateOverride(
        reviewer="dr-a",
        reason="shipping a security fix now; the recall drop is a known false-negative on one task",
        baseline_run="a",
        candidate_run="b",
        failed_metrics=["claim_recall"],
    )
    report = evaluate_gates(_record("a"), _record("b", missed=6), override=override)
    assert report.decision is Verdict.PASS
    assert report.n_failed >= 1
    assert report.override is not None and report.override.reviewer == "dr-a"
    assert any("OVERRIDE" in line for line in report.disclosed)
    assert any("recorded exception" in line for line in report.disclosed)


def test_override_reason_must_be_substantive() -> None:
    with pytest.raises(Exception):
        GateOverride(reviewer="dr-a", reason="meh", baseline_run="a", candidate_run="b")
    with pytest.raises(Exception):
        GateOverride(
            reviewer="  ",
            reason="a perfectly good reason for the override",
            baseline_run="a",
            candidate_run="b",
        )
