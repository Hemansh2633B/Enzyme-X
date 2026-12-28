"""Aggregation with intervals, and paired comparison that refuses to rank on noise.

Three rules, all of them load-bearing when someone reads a number off a report:

* a *rate* is a ratio of totals (claims matched / claims referenced), never the mean of
  per-task ratios, so a task with 8 claims is not outvoted by eight tasks with one claim each;
* a ratio of small counts gets a Wilson interval, because 3/3 is not 100 %;
* two systems are compared on *paired* tasks, by resampling the per-task differences, and a
  difference whose interval crosses zero is reported as inconclusive rather than as a win.

Costs, tokens, latency and compute are totals over the run; they are summed, never averaged,
and they are reported next to accuracy so a gain can be priced.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from statistics import mean

from enzyme_x.evaluation.contracts import MetricsBlock, MetricValue, TaskScore
from enzyme_x.evaluation.semantics import (
    ZERO_TOLERANCE_METRICS,
    MetricName,
    Verdict,
    direction_of,
)

#: Metrics that are summed over a run rather than aggregated as a ratio.
TOTAL_METRICS: frozenset[MetricName] = frozenset(
    {
        MetricName.LATENCY_MS,
        MetricName.TOKENS,
        MetricName.COST_USD,
        MetricName.COMPUTE_MINUTES,
        MetricName.RETRIES,
    }
)

#: Metrics reported as `successes / denominator` over *items* (claims, citations, tasks).
RATIO_METRICS: frozenset[MetricName] = frozenset(
    {
        MetricName.CLAIM_PRECISION,
        MetricName.CLAIM_RECALL,
        MetricName.CITATION_PRECISION,
        MetricName.CITATION_COVERAGE,
        MetricName.SPAN_VALIDITY,
        MetricName.UNSUPPORTED_CLAIM_RATE,
    }
)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Reported for every ratio because the interesting small-sample case (all tasks pass) has a
    lower bound nowhere near 1.
    """

    if n <= 0:
        return (0.0, 1.0)
    phat = successes / n
    denominator = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _ratio_value(metric: MetricName, results: Sequence[TaskScore]) -> tuple[float | None, int, int]:
    """Return (value, successes, denominator) using item counts where they exist."""

    if metric is MetricName.CLAIM_PRECISION:
        matched = sum(r.counts.get("claims_matched", 0) for r in results)
        spurious = sum(r.counts.get("claims_spurious", 0) for r in results)
        denominator = matched + spurious
        return ((matched / denominator) if denominator else None, matched, denominator)
    if metric is MetricName.CLAIM_RECALL:
        matched = sum(r.counts.get("claims_matched", 0) for r in results)
        missed = sum(r.counts.get("claims_missed", 0) for r in results)
        denominator = matched + missed
        return ((matched / denominator) if denominator else None, matched, denominator)
    if metric is MetricName.SPAN_VALIDITY:
        valid = sum(r.counts.get("spans_valid", 0) for r in results)
        total = sum(r.counts.get("spans_total", 0) for r in results)
        return ((valid / total) if total else None, valid, total)
    if metric is MetricName.UNSUPPORTED_CLAIM_RATE:
        supported = sum(r.counts.get("claims_supported", 0) for r in results)
        total = sum(r.counts.get("spans_total", 0) for r in results)
        if not total:
            return (None, 0, 0)
        unsupported = total - supported
        return (unsupported / total, unsupported, total)
    if metric is MetricName.CITATION_PRECISION:
        hits = sum(r.counts.get("citations_hit", 0) for r in results)
        selected = sum(r.counts.get("citations_selected", 0) for r in results)
        return ((hits / selected) if selected else None, hits, selected)
    if metric is MetricName.CITATION_COVERAGE:
        hits = sum(r.counts.get("citations_hit", 0) for r in results)
        expected = sum(r.counts.get("citations_expected", 0) for r in results)
        return ((hits / expected) if expected else None, hits, expected)
    raise ValueError(f"{metric.value} is not a ratio metric")


def _binary_series(metric: MetricName, results: Sequence[TaskScore]) -> list[float]:
    if metric is MetricName.TASK_COMPLETION:
        return [1.0 if r.completed else 0.0 for r in results]
    if metric is MetricName.SCHEMA_VALIDITY:
        return [1.0 if r.schema_ok else 0.0 for r in results]
    if metric is MetricName.POLICY_VIOLATION_RATE:
        return [1.0 if r.policy_violation else 0.0 for r in results]
    if metric is MetricName.TOOL_SELECTION_ACCURACY:
        return [float(r.tool_selection) for r in results if r.tool_selection is not None]
    if metric is MetricName.TOOL_ARGUMENT_ACCURACY:
        return [float(r.tool_arguments) for r in results if r.tool_arguments is not None]
    raise ValueError(f"{metric.value} is not a binary metric")


def _total_series(metric: MetricName, results: Sequence[TaskScore]) -> list[float]:
    if metric is MetricName.LATENCY_MS:
        return [float(r.usage.latency_ms) for r in results]
    if metric is MetricName.TOKENS:
        return [float(r.usage.tokens) for r in results]
    if metric is MetricName.COST_USD:
        return [float(r.usage.cost_usd) for r in results]
    if metric is MetricName.COMPUTE_MINUTES:
        return [float(r.usage.compute_minutes) for r in results]
    if metric is MetricName.RETRIES:
        return [float(r.usage.retries) for r in results]
    raise ValueError(f"{metric.value} is not a total metric")


def aggregate(
    results: Sequence[TaskScore],
    *,
    label: str,
    replay: dict[str, list[str]] | None = None,
) -> MetricsBlock:
    """Build one metrics table from scored tasks."""

    metrics: list[MetricValue] = []
    n_tasks = len(results)

    for metric in RATIO_METRICS:
        value, successes, denominator = _ratio_value(metric, results)
        if value is None:
            continue
        low, high = wilson_interval(successes, denominator)
        metrics.append(MetricValue(metric=metric, value=value, n=denominator, low=low, high=high))

    for metric in (
        MetricName.TASK_COMPLETION,
        MetricName.SCHEMA_VALIDITY,
        MetricName.POLICY_VIOLATION_RATE,
        MetricName.TOOL_SELECTION_ACCURACY,
        MetricName.TOOL_ARGUMENT_ACCURACY,
    ):
        series = _binary_series(metric, results)
        if not series:
            continue
        successes = int(round(sum(series)))
        low, high = wilson_interval(successes, len(series))
        metrics.append(
            MetricValue(
                metric=metric,
                value=successes / len(series),
                n=len(series),
                low=low,
                high=high,
            )
        )

    if replay is not None and replay:
        deterministic = [1.0 if len(set(digests)) == 1 else 0.0 for digests in replay.values()]
        successes = int(sum(deterministic))
        low, high = wilson_interval(successes, len(deterministic))
        metrics.append(
            MetricValue(
                metric=MetricName.REPLAY_SUCCESS,
                value=successes / len(deterministic),
                n=len(deterministic),
                low=low,
                high=high,
            )
        )

    for metric in TOTAL_METRICS:
        series = _total_series(metric, results)
        metrics.append(MetricValue(metric=metric, value=round(sum(series), 6), n=n_tasks))

    metrics.sort(key=lambda item: item.metric.value)
    return MetricsBlock(label=label, n_tasks=n_tasks, metrics=metrics)


def group_by(
    results: Sequence[TaskScore],
    key: Callable[[TaskScore], str],
    *,
    label_prefix: str,
) -> dict[str, MetricsBlock]:
    """Per-category or per-difficulty tables, keyed by whatever the caller groups on."""

    buckets: dict[str, list[TaskScore]] = {}
    for result in results:
        buckets.setdefault(str(key(result)), []).append(result)
    return {
        name: aggregate(items, label=f"{label_prefix}:{name}")
        for name, items in sorted(buckets.items())
    }


def bootstrap_paired(
    a: Sequence[float],
    b: Sequence[float],
    *,
    iterations: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Paired bootstrap of ``mean(a) - mean(b)`` over the same tasks.

    Returns ``(difference, low, high)``. Resampling is over *tasks*, so the interval answers
    "would this difference survive a different draw of tasks?", which is the question a
    benchmark comparison is actually asking.
    """

    if len(a) != len(b):
        raise ValueError("paired comparison needs equally long series")
    if not a:
        raise ValueError("paired comparison needs at least one pair")
    differences = [float(x) - float(y) for x, y in zip(a, b, strict=True)]
    observed = mean(differences)
    if len(differences) == 1:
        return (observed, observed, observed)
    rng = random.Random(seed)
    n = len(differences)
    means: list[float] = []
    for _ in range(max(1, iterations)):
        draw = [differences[rng.randrange(n)] for _ in range(n)]
        means.append(mean(draw))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = max(0, int(math.floor(alpha * len(means))) - 1)
    high_index = min(len(means) - 1, int(math.ceil((1 - alpha) * len(means))) - 1)
    return (observed, means[low_index], means[high_index])


def compare_paired(
    a: Sequence[float],
    b: Sequence[float],
    *,
    metric: MetricName,
    iterations: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float, Verdict, str]:
    """Decide whether a paired difference supports a claim, in the metric's own direction."""

    difference, low, high = bootstrap_paired(a, b, iterations=iterations, seed=seed)
    if low <= 0.0 <= high:
        return (
            difference,
            low,
            high,
            Verdict.INCONCLUSIVE,
            "the paired interval includes zero, so the difference is not separable from "
            "task-sampling noise",
        )
    better = difference > 0
    if direction_of(metric).value == "lower_is_better":
        better = difference < 0
    if not better:
        return (
            difference,
            low,
            high,
            Verdict.FAIL,
            "the interval excludes zero but points the wrong way for this metric",
        )
    return (
        difference,
        low,
        high,
        Verdict.PASS,
        f"the paired interval excludes zero ({low:.4f} to {high:.4f}) and points the "
        f"favourable way for {metric.value}",
    )


def gate_check(
    baseline: float | None,
    candidate: float | None,
    *,
    metric: MetricName,
    max_drop: float | None = None,
    max_increase: float | None = None,
    absolute_floor: float | None = None,
    absolute_ceiling: float | None = None,
) -> tuple[Verdict, str]:
    """One threshold decision. Zero-tolerance metrics fail on any non-zero candidate value."""

    if candidate is None:
        return (Verdict.INCONCLUSIVE, "candidate did not report this metric")
    if metric in ZERO_TOLERANCE_METRICS:
        if candidate <= 0:
            return (Verdict.PASS, "zero-tolerance metric is zero")
        return (Verdict.FAIL, f"zero-tolerance metric is {candidate}")
    if absolute_floor is not None and candidate < absolute_floor:
        return (Verdict.FAIL, f"candidate {candidate} is below the absolute floor {absolute_floor}")
    if absolute_ceiling is not None and candidate > absolute_ceiling:
        return (
            Verdict.FAIL,
            f"candidate {candidate} is above the absolute ceiling {absolute_ceiling}",
        )
    if baseline is None:
        return (Verdict.INCONCLUSIVE, "no baseline value to compare with")
    delta = candidate - baseline
    if max_drop is not None and delta < -abs(max_drop):
        return (Verdict.FAIL, f"dropped {abs(delta):.4f} (tolerated {max_drop})")
    if max_increase is not None and delta > abs(max_increase):
        return (Verdict.FAIL, f"increased {delta:.4f} (tolerated {max_increase})")
    return (Verdict.PASS, f"delta {delta:+.4f} within tolerance")


def summarise(results: Iterable[TaskScore]) -> dict[str, int]:
    items = list(results)
    return {
        "n_tasks": len(items),
        "n_completed": sum(1 for item in items if item.completed),
        "n_violations": sum(1 for item in items if item.policy_violation),
        "n_errors": sum(1 for item in items if not item.schema_ok),
    }


__all__ = [
    "RATIO_METRICS",
    "TOTAL_METRICS",
    "aggregate",
    "bootstrap_paired",
    "compare_paired",
    "gate_check",
    "group_by",
    "summarise",
    "wilson_interval",
]
