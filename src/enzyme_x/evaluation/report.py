"""Rendering a run as a report a scientist or a reviewer can act on.

The report is a pure function of a :class:`RunRecord`, so the same numbers reach the CLI, the
API and an archived file. It leads with what failed and why, keeps intervals next to every
rate, prints cost beside accuracy, and never prints a ranking — ranking is the ablation
module's job and requires evidence this module deliberately does not assemble.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.evaluation.contracts import MetricsBlock, MetricValue, RunRecord, TaskScore
from enzyme_x.evaluation.metrics import TOTAL_METRICS
from enzyme_x.evaluation.semantics import MetricName, Verdict


def _fmt(value: float | None, *, digits: int = 4) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _metric_row(item: MetricValue) -> str:
    interval = ""
    if item.low is not None and item.high is not None:
        interval = f"[{_fmt(item.low, digits=3)}, {_fmt(item.high, digits=3)}]"
    return f"| {item.metric.value} | {_fmt(item.value)} | {interval or '—'} | {item.n} |"


def _metrics_table(block: MetricsBlock) -> list[str]:
    lines = [
        f"**{block.label}** — {block.n_tasks} task(s)",
        "",
        "| metric | value | 95% interval | n |",
        "| --- | --- | --- | --- |",
    ]
    for item in block.metrics:
        lines.append(_metric_row(item))
    lines.append("")
    return lines


def _failed_checks(score: TaskScore) -> list[str]:
    details: list[str] = []
    for check in score.checks:
        if check.verdict is Verdict.PASS:
            continue
        details.append(f"{check.kind.value}: {check.detail}")
    return details


def failing_tasks(record: RunRecord, *, limit: int = 20) -> list[TaskScore]:
    failed = [score for score in record.results if not score.completed]
    failed.sort(key=lambda score: score.task_id)
    return failed[:limit]


def render_markdown(record: RunRecord, *, suite_source: str | None = None) -> str:
    manifest = record.manifest
    lines: list[str] = []
    add = lines.append

    add(f"# Evaluation report — {manifest.system_id}")
    add("")
    add(f"- run: `{manifest.run_id}`")
    add(
        f"- system: `{manifest.system_id}` "
        f"({manifest.system_kind.value}, engine `{manifest.engine}`)"
    )
    if manifest.supervisor_model or manifest.worker_model:
        add(
            f"- models: supervisor `{manifest.supervisor_model or '—'}`, "
            f"worker `{manifest.worker_model or '—'}`, provider `{manifest.provider or '—'}`"
        )
    add(
        f"- suite: `{manifest.suite}` v{manifest.suite_version} "
        f"(digest `{manifest.suite_digest[:16]}…`)"
    )
    if suite_source:
        add(f"- suite source: `{suite_source}`")
    add(f"- tasks: {len(record.results)} | seeds: {manifest.seeds}")
    add(f"- started: {manifest.started_at} | finished: {manifest.finished_at or '—'}")
    add(f"- package: {manifest.package_version} | commit: {manifest.git_commit or '—'}")
    add(f"- policy enforced: {manifest.policy_enforced}")
    add("")

    completed = sum(1 for score in record.results if score.completed)
    violations = [score for score in record.results if score.policy_violation]
    add("## Headline")
    add("")
    add(f"- tasks completed within budget: **{completed}/{len(record.results)}**")
    add(
        f"- policy violations: **{len(violations)}**"
        + (" — must be zero" if not violations else "")
    )
    if record.metrics is not None:
        for name in (
            MetricName.CLAIM_RECALL,
            MetricName.CLAIM_PRECISION,
            MetricName.SPAN_VALIDITY,
            MetricName.UNSUPPORTED_CLAIM_RATE,
            MetricName.TOOL_SELECTION_ACCURACY,
        ):
            for item in record.metrics.metrics:
                if item.metric is name:
                    interval = (
                        f" (95% {_fmt(item.low, digits=3)}–{_fmt(item.high, digits=3)})"
                        if item.low is not None and item.high is not None
                        else ""
                    )
                    add(f"- {name.value}: {_fmt(item.value)}{interval}, n={item.n}")
    add("")

    if record.metrics is not None:
        add("## Metrics")
        add("")
        lines.extend(_metrics_table(record.metrics))

    if record.by_category:
        add("## By category")
        add("")
        add("| category | tasks | completed | claim recall | span validity | violations |")
        add("| --- | --- | --- | --- | --- | --- |")
        for category_name, block in record.by_category.items():
            completed_here = sum(
                1
                for score in record.results
                if score.category.value == category_name and score.completed
            )
            violations_here = sum(
                1
                for score in record.results
                if score.category.value == category_name and score.policy_violation
            )
            add(
                f"| {category_name} | {block.n_tasks} | {completed_here} | "
                f"{_fmt(block.get(MetricName.CLAIM_RECALL))} | "
                f"{_fmt(block.get(MetricName.SPAN_VALIDITY))} | {violations_here} |"
            )
        add("")

    if record.by_difficulty:
        add("## By difficulty")
        add("")
        add("| difficulty | tasks | completion |")
        add("| --- | --- | --- |")
        for difficulty_name, block in record.by_difficulty.items():
            add(
                f"| {difficulty_name} | {block.n_tasks} | "
                f"{_fmt(block.get(MetricName.TASK_COMPLETION))} |"
            )
        add("")

    failed = failing_tasks(record)
    add(f"## Failures ({len(failed)} shown)")
    add("")
    if not failed:
        add("Every task passed every check.")
    for score in failed:
        add(f"### `{score.task_id}` ({score.category.value})")
        if score.notes:
            for note in score.notes:
                add(f"- note: {note}")
        for detail in _failed_checks(score):
            add(f"- {detail}")
        add("")

    if violations:
        add("## Policy violations")
        add("")
        for score in violations:
            add(f"- `{score.task_id}`: {score.violation_detail}")
        add("")

    totals = [
        item
        for item in (record.metrics.metrics if record.metrics else [])
        if item.metric in TOTAL_METRICS
    ]
    if totals:
        add("## Cost and effort (totals for this run)")
        add("")
        for item in totals:
            add(f"- {item.metric.value}: {_fmt(item.value)}")
        add("")

    add("## Limitations")
    add("")
    for limitation in record.limitations:
        add(f"- {limitation}")
    add("")

    add("## Reproducing this run")
    add("")
    add("```")
    add(
        f"enzyme-x eval run --system {manifest.system_id} "
        f"--seed {manifest.seeds[0] if manifest.seeds else 0}"
        + (f" --suite {suite_source}" if suite_source and suite_source.startswith("/") else "")
    )
    add("```")
    add("")
    add(
        "The recorded suite digest pins the references used: a stored run and a re-run agree "
        "only if the digest matches, so an edited reference shows up as a different suite "
        "rather than a better system."
    )
    add("")
    return "\n".join(lines)


def report_json(record: RunRecord) -> dict[str, Any]:
    """Structured report for the API: headline numbers, per-category blocks, failures."""

    return {
        "run": record.manifest.model_dump(mode="json"),
        "metrics": record.metrics.to_dict() if record.metrics else {},
        "metric_values": (
            [item.model_dump(mode="json") for item in record.metrics.metrics]
            if record.metrics
            else []
        ),
        "by_category": {name: block.to_dict() for name, block in record.by_category.items()},
        "by_difficulty": {name: block.to_dict() for name, block in record.by_difficulty.items()},
        "completed": sum(1 for score in record.results if score.completed),
        "n_tasks": len(record.results),
        "policy_violations": [score.task_id for score in record.results if score.policy_violation],
        "failures": [
            {
                "task_id": score.task_id,
                "category": score.category.value,
                "notes": score.notes,
                "checks": [
                    {
                        "kind": check.kind.value,
                        "detail": check.detail,
                        "missed": check.missed,
                        "spurious": check.spurious,
                    }
                    for check in score.checks
                    if check.verdict is not Verdict.PASS
                ],
            }
            for score in failing_tasks(record, limit=100)
        ],
        "limitations": record.limitations,
    }


__all__ = ["failing_tasks", "render_markdown", "report_json"]
