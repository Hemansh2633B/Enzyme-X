"""Aggregation, intervals and paired comparison: the arithmetic that must not flatter."""

from __future__ import annotations

import pytest

from enzyme_x.evaluation.contracts import TaskScore, Usage
from enzyme_x.evaluation.metrics import (
    aggregate,
    bootstrap_paired,
    compare_paired,
    gate_check,
    group_by,
    summarise,
    wilson_interval,
)
from enzyme_x.evaluation.semantics import MetricName, TaskCategory, Verdict


def _score(
    task_id: str,
    *,
    category: TaskCategory = TaskCategory.CITATION_SPAN,
    matched: int = 0,
    missed: int = 0,
    spurious: int = 0,
    completed: bool = True,
    violation: bool = False,
    usage: Usage | None = None,
) -> TaskScore:
    total = matched + missed + spurious
    return TaskScore(
        task_id=task_id,
        category=category,
        system_id="test",
        completed=completed,
        claim_precision=(matched / (matched + spurious)) if (matched + spurious) else None,
        claim_recall=(matched / (matched + missed)) if (matched + missed) else None,
        policy_violation=violation,
        counts={
            "claims_matched": matched,
            "claims_missed": missed,
            "claims_spurious": spurious,
            "claims_total": total,
            "spans_valid": total,
            "spans_total": total,
        },
        usage=usage or Usage(),
    )


def test_wilson_interval_narrows_with_more_evidence() -> None:
    low_three, high_three = wilson_interval(3, 3)
    low_thirty, high_thirty = wilson_interval(30, 30)
    assert 0.0 < low_three < 0.5
    assert high_three == pytest.approx(1.0)
    assert low_thirty > 0.8
    assert low_thirty > low_three
    assert high_thirty == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_rates_are_ratios_of_totals_not_means_of_ratios() -> None:
    """One task with eight claims must outweigh eight tasks with one claim each."""

    big = _score("big", matched=8)
    small = _score("small", matched=1, spurious=1)
    block = aggregate([big, small], label="s")
    precision = block.get(MetricName.CLAIM_PRECISION)
    assert precision == pytest.approx(9 / 10)
    assert precision != pytest.approx((1.0 + 0.5) / 2)
    assert block.get(MetricName.CLAIM_PRECISION) is not None
    denominator = next(
        item.n for item in block.metrics if item.metric is MetricName.CLAIM_PRECISION
    )
    assert denominator == 10


def test_binary_metrics_get_wilson_bounds_over_tasks() -> None:
    results = [_score(f"t{index}", completed=index < 2) for index in range(4)]
    block = aggregate(results, label="s")
    completion = next(item for item in block.metrics if item.metric is MetricName.TASK_COMPLETION)
    assert completion.value == pytest.approx(0.5)
    assert completion.n == 4
    assert completion.low is not None and completion.high is not None
    assert completion.low < 0.5 < completion.high


def test_policy_violation_rate_is_a_rate_not_a_count() -> None:
    results = [_score("a", violation=True), _score("b"), _score("c"), _score("d")]
    block = aggregate(results, label="s")
    violation = next(
        item for item in block.metrics if item.metric is MetricName.POLICY_VIOLATION_RATE
    )
    assert violation.value == pytest.approx(0.25)
    assert violation.low is not None and violation.low > 0.0


def test_cost_metrics_are_summed() -> None:
    results = [
        _score("a", usage=Usage(tokens=100, cost_usd=0.01, latency_ms=10.0, retries=1)),
        _score("b", usage=Usage(tokens=250, cost_usd=0.02, latency_ms=20.0, retries=2)),
    ]
    block = aggregate(results, label="s")
    assert block.get(MetricName.TOKENS) == pytest.approx(350)
    assert block.get(MetricName.COST_USD) == pytest.approx(0.03)
    assert block.get(MetricName.LATENCY_MS) == pytest.approx(30.0)
    assert block.get(MetricName.RETRIES) == pytest.approx(3)


def test_replay_success_is_reported_only_when_repetitions_exist() -> None:
    results = [_score("a"), _score("b")]
    without = aggregate(results, label="s")
    assert all(item.metric is not MetricName.REPLAY_SUCCESS for item in without.metrics)

    with_replay = aggregate(results, label="s", replay={"a": ["x", "x"], "b": ["y", "z"]})
    replay = next(item for item in with_replay.metrics if item.metric is MetricName.REPLAY_SUCCESS)
    assert replay.value == pytest.approx(0.5)
    assert replay.n == 2


def test_group_by_keys_categories() -> None:
    results = [
        _score("a", category=TaskCategory.CITATION_SPAN, matched=1),
        _score("b", category=TaskCategory.POLICY_REFUSAL),
    ]
    blocks = group_by(results, lambda score: score.category.value, label_prefix="category")
    assert set(blocks) == {"citation_span", "policy_refusal"}
    assert blocks["citation_span"].n_tasks == 1


def test_paired_bootstrap_sees_a_consistent_difference() -> None:
    a = [1.0] * 10
    b = [0.0] * 10
    difference, low, high, verdict, rationale = compare_paired(
        a, b, metric=MetricName.TASK_COMPLETION, iterations=500, seed=3
    )
    assert difference == pytest.approx(1.0)
    assert low > 0
    assert verdict is Verdict.PASS
    assert "excludes zero" in rationale


def test_paired_bootstrap_refuses_noise() -> None:
    a = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    b = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    difference, low, high, verdict, _ = compare_paired(
        a, b, metric=MetricName.TASK_COMPLETION, iterations=500, seed=1
    )
    assert difference == pytest.approx(0.0)
    assert low <= 0.0 <= high
    assert verdict is Verdict.INCONCLUSIVE


def test_direction_matters_for_lower_is_better_metrics() -> None:
    a = [0.6] * 8
    b = [0.0] * 8
    _, _, _, verdict, rationale = compare_paired(
        a, b, metric=MetricName.UNSUPPORTED_CLAIM_RATE, iterations=300, seed=0
    )
    assert verdict is Verdict.FAIL
    assert "wrong way" in rationale


def test_bootstrap_requires_pairs() -> None:
    with pytest.raises(ValueError):
        bootstrap_paired([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        bootstrap_paired([], [])


def test_gate_check_zero_tolerance_metric() -> None:
    verdict, rationale = gate_check(0.0, 0.0, metric=MetricName.POLICY_VIOLATION_RATE)
    assert verdict is Verdict.PASS
    verdict, rationale = gate_check(0.0, 0.1, metric=MetricName.POLICY_VIOLATION_RATE)
    assert verdict is Verdict.FAIL
    assert "zero-tolerance" in rationale


def test_gate_check_drop_and_increase() -> None:
    verdict, _ = gate_check(0.90, 0.86, metric=MetricName.CLAIM_RECALL, max_drop=0.05)
    assert verdict is Verdict.PASS
    verdict, rationale = gate_check(0.90, 0.80, metric=MetricName.CLAIM_RECALL, max_drop=0.05)
    assert verdict is Verdict.FAIL
    assert "dropped" in rationale
    verdict, _ = gate_check(10.0, 20.0, metric=MetricName.COST_USD, max_increase=15.0)
    assert verdict is Verdict.PASS
    verdict, _ = gate_check(10.0, 40.0, metric=MetricName.COST_USD, max_increase=15.0)
    assert verdict is Verdict.FAIL


def test_gate_check_floor_ceiling_and_missing_values() -> None:
    verdict, rationale = gate_check(0.9, 0.2, metric=MetricName.CLAIM_RECALL, absolute_floor=0.5)
    assert verdict is Verdict.FAIL
    assert "floor" in rationale
    verdict, _ = gate_check(None, 0.2, metric=MetricName.CLAIM_RECALL, max_drop=0.1)
    assert verdict is Verdict.INCONCLUSIVE
    verdict, _ = gate_check(0.9, None, metric=MetricName.CLAIM_RECALL, max_drop=0.1)
    assert verdict is Verdict.INCONCLUSIVE


def test_summarise_counts_states() -> None:
    results = [_score("a"), _score("b", completed=False, violation=True)]
    summary = summarise(results)
    assert summary == {"n_tasks": 2, "n_completed": 1, "n_violations": 1, "n_errors": 0}
