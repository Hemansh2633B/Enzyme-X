"""Regression gates: did this change make the harness worse?

A gate compares two stored runs of the *same* suite digest. It refuses to compare across suite
digests (a changed reference is not a changed system), refuses to compare runs too small to say
anything, and treats a policy violation as an automatic failure regardless of how good the
accuracy looks.

An override exists because real projects have emergencies. It requires a named human, a written
reason, and it is *disclosed* in the report with the metrics it covered: the record says
"merged anyway, here is who and why", never "passed".
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import (
    GateOverride,
    GateReport,
    GateThresholds,
    MetricsBlock,
    RunRecord,
    Threshold,
    ThresholdOutcome,
)
from enzyme_x.evaluation.metrics import gate_check
from enzyme_x.evaluation.semantics import MetricName, Verdict
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

THRESHOLDS_FILENAME = "thresholds_v1.yaml"


def load_thresholds(path: Path | str | None = None) -> GateThresholds:
    if path is None:
        text = (
            resources.files("enzyme_x.evaluation")
            .joinpath("data")
            .joinpath(THRESHOLDS_FILENAME)
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    payload: dict[str, Any] = yaml.safe_load(text)
    return GateThresholds.model_validate(payload)


def _block_for(record: RunRecord, category: str | None) -> MetricsBlock | None:
    if category:
        return record.by_category.get(category)
    return record.metrics


def _metric_value(block: MetricsBlock | None, metric: MetricName) -> float | None:
    return block.get(metric) if block is not None else None


def _evaluate_threshold(
    threshold: Threshold, baseline: RunRecord, candidate: RunRecord
) -> ThresholdOutcome:
    base_block = _block_for(baseline, threshold.category)
    cand_block = _block_for(candidate, threshold.category)
    base_value = _metric_value(base_block, threshold.metric)
    cand_value = _metric_value(cand_block, threshold.metric)
    verdict, rationale = gate_check(
        base_value,
        cand_value,
        metric=threshold.metric,
        max_drop=threshold.max_drop,
        max_increase=threshold.max_increase,
        absolute_floor=threshold.absolute_floor,
        absolute_ceiling=threshold.absolute_ceiling,
    )
    if threshold.required is False and verdict is Verdict.FAIL:
        return ThresholdOutcome(
            metric=threshold.metric,
            category=threshold.category,
            baseline=base_value,
            candidate=cand_value,
            delta=None
            if base_value is None or cand_value is None
            else round(cand_value - base_value, 6),
            verdict=Verdict.INCONCLUSIVE,
            rationale=f"informational threshold, not blocking: {rationale}",
        )
    return ThresholdOutcome(
        metric=threshold.metric,
        category=threshold.category,
        baseline=base_value,
        candidate=cand_value,
        delta=None
        if base_value is None or cand_value is None
        else round(cand_value - base_value, 6),
        verdict=verdict,
        rationale=rationale,
    )


def evaluate_gates(
    baseline: RunRecord,
    candidate: RunRecord,
    thresholds: GateThresholds | None = None,
    *,
    override: GateOverride | None = None,
) -> GateReport:
    """Compare two stored runs and decide whether the candidate may proceed."""

    thresholds = thresholds or load_thresholds()
    disclosed: list[str] = [f"thresholds version {thresholds.version}"]

    if (
        baseline.manifest.suite_digest != candidate.manifest.suite_digest
        and not thresholds.allow_cross_suite
    ):
        disclosed.append(
            "runs were scored on different suite digests "
            f"({baseline.manifest.suite_digest[:12]}… vs {candidate.manifest.suite_digest[:12]}…); "
            "an edited reference is not a changed system, so no gate decision is made"
        )
        return GateReport(
            baseline_run=baseline.manifest.run_id,
            candidate_run=candidate.manifest.run_id,
            suite_version=candidate.manifest.suite_version,
            thresholds_version=thresholds.version,
            outcomes=[],
            decision=Verdict.SKIPPED,
            n_failed=0,
            override=None,
            disclosed=disclosed,
        )

    small = [
        f"{name}:{len(record.results)}"
        for name, record in (("baseline", baseline), ("candidate", candidate))
        if len(record.results) < thresholds.min_tasks
    ]
    if small:
        disclosed.append(
            f"runs carry fewer than the {thresholds.min_tasks} tasks a gate needs ({small}); "
            "a threshold on three tasks is noise"
        )
        return GateReport(
            baseline_run=baseline.manifest.run_id,
            candidate_run=candidate.manifest.run_id,
            suite_version=candidate.manifest.suite_version,
            thresholds_version=thresholds.version,
            outcomes=[],
            decision=Verdict.INCONCLUSIVE,
            n_failed=0,
            override=None,
            disclosed=disclosed,
        )

    outcomes = [
        _evaluate_threshold(threshold, baseline, candidate) for threshold in thresholds.thresholds
    ]
    failed = [outcome for outcome in outcomes if outcome.verdict is Verdict.FAIL]
    decision = Verdict.FAIL if failed else Verdict.PASS

    if decision is Verdict.FAIL:
        disclosed.append(
            "failed: "
            + "; ".join(f"{outcome.metric.value} {outcome.rationale}" for outcome in failed)
        )

    if override is not None:
        if (
            override.baseline_run != baseline.manifest.run_id
            or override.candidate_run != candidate.manifest.run_id
        ):
            raise DataValidationError(
                "override names different runs than the ones being compared",
                {
                    "override": [override.baseline_run, override.candidate_run],
                    "compared": [baseline.manifest.run_id, candidate.manifest.run_id],
                },
            )
        if decision is Verdict.FAIL:
            decision = Verdict.PASS
            disclosed.append(
                f"OVERRIDE by {override.reviewer} at {override.decided_at}: "
                f"{override.reason!r} (scope {override.scope}); "
                f"failed metrics were {[outcome.metric.value for outcome in failed]}. "
                "This is a recorded exception, not a pass."
            )

    return GateReport(
        baseline_run=baseline.manifest.run_id,
        candidate_run=candidate.manifest.run_id,
        suite_version=candidate.manifest.suite_version,
        thresholds_version=thresholds.version,
        outcomes=outcomes,
        decision=decision,
        n_failed=len(failed),
        override=override,
        disclosed=disclosed,
    )


__all__ = ["THRESHOLDS_FILENAME", "evaluate_gates", "load_thresholds"]
