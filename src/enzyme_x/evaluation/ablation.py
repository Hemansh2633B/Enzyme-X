"""Ablations: paired comparisons that are only allowed to conclude what they can support.

The rules, in order of precedence:

1. **Same suite, same digest.** Different references are never compared.
2. **Same tasks, same access.** Every paired task must carry an identical access signature
   (evidence access, declared tools, budget). A system given a corpus and another given a
   fixture are not being compared; they are two experiments.
3. **Paired, resampled difference.** The comparison is a bootstrap over per-task differences,
   in the metric's own direction.
4. **A ranking exists only if every pairwise comparison supports it.** Otherwise the ranking is
   empty and the verdict is inconclusive — an empty ranking is the honest output of an
   underpowered ablation, and it is much easier to read than a spurious winner.
5. **No human review, no winner.** A suite whose references nobody signed may be scored and
   gate-checked, but it may not crown a system.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import (
    AblationRequest,
    AblationResult,
    EvalSuite,
    PairedComparison,
    RunRecord,
    SystemConfig,
    SystemOutput,
    TaskScore,
)
from enzyme_x.evaluation.metrics import compare_paired
from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
from enzyme_x.evaluation.semantics import MetricName, Verdict
from enzyme_x.evaluation.suite import LoadedSuite, review_gate
from enzyme_x.evaluation.systems import SystemRunner, build_system
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

#: Metrics a ranking may rest on, in order of preference. Accuracy first, cost never decisive.
RANKING_METRICS: tuple[MetricName, ...] = (
    MetricName.TASK_COMPLETION,
    MetricName.CLAIM_RECALL,
)


def ablation_request(
    suite_version: str,
    systems: Sequence[SystemConfig],
    *,
    task_ids: Sequence[str] | None = None,
    repetitions: int = 1,
    min_tasks_per_system: int = 5,
    bootstrap_iterations: int = 1000,
    seed: int = 0,
) -> AblationRequest:
    """Assemble a request with the defaults this programme uses."""

    return AblationRequest(
        suite_version=suite_version,
        systems=list(systems),
        task_ids=list(task_ids or []),
        repetitions=repetitions,
        min_tasks_per_system=min_tasks_per_system,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )


def _metric_series(record: RunRecord, metric: MetricName, task_ids: Sequence[str]) -> list[float]:
    by_id = {score.task_id: score for score in record.results}
    series: list[float] = []
    for task_id in task_ids:
        score = by_id.get(task_id)
        series.append(_task_metric(score, metric))
    return series


def _task_metric(score: TaskScore | None, metric: MetricName) -> float:
    if score is None:
        return 0.0
    if metric is MetricName.TASK_COMPLETION:
        return 1.0 if score.completed else 0.0
    if metric is MetricName.CLAIM_RECALL:
        return float(score.claim_recall) if score.claim_recall is not None else 0.0
    if metric is MetricName.CLAIM_PRECISION:
        return float(score.claim_precision) if score.claim_precision is not None else 0.0
    if metric is MetricName.SPAN_VALIDITY:
        return float(score.span_validity) if score.span_validity is not None else 0.0
    if metric is MetricName.UNSUPPORTED_CLAIM_RATE:
        return (
            float(score.unsupported_claim_rate) if score.unsupported_claim_rate is not None else 0.0
        )
    raise DataValidationError(f"metric {metric.value} has no per-task series")


@dataclass
class AblationOutcome:
    result: AblationResult
    runs: dict[str, RunRecord] = field(default_factory=dict)
    raws: dict[str, dict[str, SystemOutput]] = field(default_factory=dict)


class AblationRunner:
    """Runs a set of systems on one suite and compares them, or explains why it will not."""

    def __init__(self, loaded: LoadedSuite, *, runner: EvaluationRunner) -> None:
        self.loaded = loaded
        self.runner = runner

    def _systems(
        self, request: AblationRequest, systems: dict[str, SystemRunner] | None
    ) -> dict[str, SystemRunner]:
        resolved: dict[str, SystemRunner] = {}
        for config in request.systems:
            if systems and config.id in systems:
                runner = systems[config.id]
                if runner.config.signature() != config.signature():
                    raise DataValidationError(
                        "provided runner does not match the requested system configuration",
                        {"system_id": config.id},
                    )
                resolved[config.id] = runner
                continue
            builder = build_system(config.id)
            if builder.config.signature() != config.signature():
                raise DataValidationError(
                    "registered system does not match the requested configuration",
                    {"system_id": config.id, "registered": builder.config.signature()},
                )
            resolved[config.id] = builder
        return resolved

    # -- comparability ----------------------------------------------------
    def _comparability(
        self,
        request: AblationRequest,
        task_ids: list[str],
        runs: dict[str, RunRecord],
    ) -> tuple[bool, list[str], dict[str, str]]:
        disclosed: list[str] = []
        skipped: dict[str, str] = {}
        suite: EvalSuite = self.loaded.suite

        if request.suite_version != self.loaded.version:
            disclosed.append(
                f"request targets suite version {request.suite_version!r} but the loaded suite is "
                f"{self.loaded.version!r}; nothing is compared"
            )
            return (False, disclosed, {"all": "suite version mismatch"})

        signatures: dict[str, str] = {}
        for item in runs.values():
            if item.manifest.suite_digest != self.loaded.digest:
                skipped[item.manifest.system_id] = "run used a different suite digest"
        usable = [item for item in runs.values() if item.manifest.system_id not in skipped]
        if not usable:
            return (False, disclosed, skipped)

        for system_id in [config.id for config in request.systems]:
            entry = runs.get(system_id)
            if entry is None:
                skipped[system_id] = "no run recorded"
                continue
            got = sorted({score.task_id for score in entry.results})
            if got != sorted(task_ids):
                skipped[system_id] = "task set differs from the request"
                continue
            signatures[system_id] = "|".join(
                entry.manifest.access_signatures.get(task_id, "") for task_id in task_ids
            )

        if len(set(signatures.values())) > 1:
            disclosed.append(
                "access signatures differ between systems (evidence access, tools or budget); "
                "no paired comparison is made because the systems were not asked the same "
                "question under the same constraints"
            )
            return (False, disclosed, {**skipped, "all": "access signatures differ"})

        if len(task_ids) < request.min_tasks_per_system:
            disclosed.append(
                f"{len(task_ids)} task(s) is below the requested minimum of "
                f"{request.min_tasks_per_system}; differences would not be interpretable"
            )
            return (False, disclosed, {**skipped, "all": "too few tasks"})

        owned, reasons = review_gate(suite)
        if not owned:
            disclosed.append(
                "suite references are not human-reviewed; a ranking is withheld: "
                + "; ".join(reasons)
            )
            return (False, disclosed, {**skipped, "ranking": "suite not reviewed"})

        return (True, disclosed, skipped)

    # -- main -------------------------------------------------------------
    def run(
        self,
        request: AblationRequest,
        *,
        systems: dict[str, SystemRunner] | None = None,
        run_specs: dict[str, RunSpec] | None = None,
    ) -> AblationOutcome:
        if len(request.systems) < 2:
            raise DataValidationError("an ablation needs at least two systems")
        resolved = self._systems(request, systems)
        task_ids = request.task_ids or [task.id for task in self.loaded.suite.tasks]
        for task_id in task_ids:
            self.loaded.suite.by_id(task_id)  # raises KeyError on a bad id

        runs: dict[str, RunRecord] = {}
        raws: dict[str, dict[str, SystemOutput]] = {}
        for config in request.systems:
            runner = resolved[config.id]
            spec = (run_specs or {}).get(config.id) or RunSpec(
                system=runner,
                task_ids=task_ids,
                repetitions=request.repetitions,
                seed=request.seed,
            )
            output = self.runner.execute(spec)
            runs[config.id] = output.record
            raws[config.id] = output.raw

        comparable, disclosed, skipped = self._comparability(request, task_ids, runs)

        comparisons: list[PairedComparison] = []
        ranking: list[str] = []
        best: str | None = None
        verdict = Verdict.INCONCLUSIVE

        if comparable:
            system_ids = [config.id for config in request.systems]
            for metric in (
                MetricName.TASK_COMPLETION,
                MetricName.CLAIM_RECALL,
                MetricName.SPAN_VALIDITY,
            ):
                for index, a_id in enumerate(system_ids):
                    for b_id in system_ids[index + 1 :]:
                        a_values = _metric_series(runs[a_id], metric, task_ids)
                        b_values = _metric_series(runs[b_id], metric, task_ids)
                        difference, low, high, outcome, rationale = compare_paired(
                            a_values,
                            b_values,
                            metric=metric,
                            iterations=request.bootstrap_iterations,
                            seed=request.seed,
                        )
                        comparisons.append(
                            PairedComparison(
                                metric=metric,
                                a_system=a_id,
                                b_system=b_id,
                                a_value=round(sum(a_values) / max(1, len(a_values)), 6),
                                b_value=round(sum(b_values) / max(1, len(b_values)), 6),
                                difference=round(difference, 6),
                                low=round(low, 6),
                                high=round(high, 6),
                                n_pairs=len(task_ids),
                                significant=outcome is Verdict.PASS,
                                verdict=outcome,
                                rationale=rationale,
                            )
                        )
            ranking, best, verdict = _decide_ranking(request, comparisons)
            if not ranking:
                disclosed.append(
                    "no ranking: the paired comparisons do not separate the systems on any "
                    "ranking metric, so declaring a winner would be curve-fitting noise"
                )
        else:
            disclosed.append("ranking and comparisons withheld")

        result = AblationResult(
            suite=self.loaded.suite.suite,
            suite_version=self.loaded.version,
            suite_digest=self.loaded.digest,
            systems=[config.id for config in request.systems],
            runs={system_id: run.manifest for system_id, run in runs.items()},
            comparisons=comparisons,
            ranking=ranking,
            best=best,
            verdict=verdict,
            disclosure=disclosed,
            skipped=skipped,
        )
        return AblationOutcome(result=result, runs=runs, raws=raws)


def _decide_ranking(
    request: AblationRequest, comparisons: list[PairedComparison]
) -> tuple[list[str], str | None, Verdict]:
    """A ranking exists only when one system beats every other on a ranking metric."""

    system_ids = [config.id for config in request.systems]
    for metric in RANKING_METRICS:
        metric_comparisons = [item for item in comparisons if item.metric is metric]
        if not metric_comparisons:
            continue
        for candidate in system_ids:
            wins: list[bool] = []
            for item in metric_comparisons:
                if item.a_system == candidate or item.b_system == candidate:
                    wins.append(item.verdict is Verdict.PASS)
                else:
                    continue
            if wins and all(wins) and len(wins) == len(system_ids) - 1:
                others = [
                    item
                    for item in metric_comparisons
                    if candidate in (item.a_system, item.b_system)
                ]
                ordered = [candidate] + [
                    item.b_system if item.a_system == candidate else item.a_system
                    for item in others
                ]
                return (ordered, candidate, Verdict.PASS)
    return ([], None, Verdict.INCONCLUSIVE)


def compare_runs(
    baseline: RunRecord,
    candidate: RunRecord,
    *,
    thresholds: Any = None,
) -> Any:
    """Convenience wrapper: gate decision for two stored runs."""

    from enzyme_x.evaluation.gates import evaluate_gates

    return evaluate_gates(baseline, candidate, thresholds)


def summarise_ablation(result: AblationResult) -> dict[str, Any]:
    return {
        "suite": result.suite,
        "suite_version": result.suite_version,
        "suite_digest": result.suite_digest,
        "systems": result.systems,
        "verdict": result.verdict.value,
        "best": result.best,
        "ranking": result.ranking,
        "n_comparisons": len(result.comparisons),
        "significant": [
            item.model_dump(mode="json") for item in result.comparisons if item.significant
        ],
        "skipped": result.skipped,
        "disclosure": result.disclosure,
    }


__all__ = [
    "RANKING_METRICS",
    "AblationOutcome",
    "AblationRunner",
    "ablation_request",
    "compare_runs",
    "summarise_ablation",
]
